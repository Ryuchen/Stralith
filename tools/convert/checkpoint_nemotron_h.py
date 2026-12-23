"""A `nemotron_h` pack from NVIDIA's BF16 Hugging Face checkpoint (Nemotron-Labs Cascade-3-30B-A3B), for
tools/convert/convert.py --checkpoint DIR. The contract (names, shapes, forms, metadata) is tools/convert/
arch/nemotron_h.py and tools/convert/NEMOTRON_H_PACK.md.

  gguf                every non-expert tensor under the pack's names (`arch.nemotron_h.expected_tensors`):
                        - BF16 matrices copied bit for bit from the shards (token embedding, output head, Mamba2
                          in_proj / out_proj, attention q / k / v / out, router, shared experts)
                        - F32 norms widened from BF16 (layer norms, the Mamba2 gated-RMSNorm weight)
                        - F32 Mamba2 1-D parameters (dt_bias, D), ssm_a = -exp(A_log) evaluated in float32, the
                          depthwise conv1d weight as F32 rows [channel][tap] and its bias, the router's
                          e_score_correction_bias as stored F32
  experts / experts.layout   the 23 MoE layers' 128 routed experts, NVFP4 (type 40), rounded once from BF16:
                        each expert blob is [up | down] NVFP4 blocks (up [1856, 2688], down [2688, 1856]) followed by
                        FP32 {s_up, s_up, s_down, 0}, zero-padded to 144 bytes; per matrix the tensor scale is
                        amax / (6 x 448), per 16 values the UE4M3 scale of least squared error among half to four
                        times amax / 6, E2M1 magnitudes to nearest (checkpoint_qwen35.fp4q_rows, as qwen35moe uses)
  tokenizer/*, meta   from config.json, generation_config.json, tokenizer.json, tokenizer_config.json,
                        chat_template.jinja and README.md: gguf_kv (nemotron_h.* geometry, tokenizer.ggml.*,
                        tokenizer.chat_template, tokenizer.chat_protocol "nemotron"), meta.arch / geometry /
                        tensors / checkpoint / license / sources

No dense pool, no hc8 (the model has no hyper-connections), no drafter or vision section. The routed experts are
quantized on CPU workers; 23 x 128 experts = 16.52 GB at 5,612,688 bytes each. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time
from collections import Counter

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _p in (str(HERE.parent), str(HERE)):   # for model_file, tokenizer
    if _p not in sys.path:
        sys.path.insert(0, _p)

import arch.nemotron_h as N  # noqa: E402
import checkpoint as C  # noqa: E402
import checkpoint_qwen35 as Q  # noqa: E402
import model_sections as S  # noqa: E402
from checkpoint_experts import nvfp4_rows  # noqa: E402
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "nemotron_h"
EXPERTS_PER_JOB = 8                 # 16 matrices a job, ~7 s of CPU rounding at 1856 x 2688
DEFAULT_NAME = "Nemotron-Labs-Cascade-3-30B-A3B NVFP4"
TYPE_ID = {"F32": 0, "BF16": 30}
METHODS = {
    "widen": "bf16->f32 widening", "ssm_a": "A = -exp(A_log), evaluated in float32",
    "conv": "conv1d weight [channels, 1, kernel] stored F32 row-major [channels][kernel]; meta shape [kernel, channels]",
}


def _error(msg: str):
    raise S.ConvertError(msg)


class Tensor:
    """One non-expert `gguf` tensor of the pack, read from one Hugging Face safetensors tensor."""

    def __init__(self, ck: C.Checkpoint, spec: N.TensorSpec, info, how: str):
        self.ck = ck
        self.name, self.form, self.how, self.ne, self.src = spec.name, spec.form, how, spec.ne, spec.source
        self.path, self.offset, self.dtype, self.shape, self.nbytes = info
        self.bytes = spec.expected_bytes()
        self.type_id = TYPE_ID[spec.form]

    def part(self):
        """The `add_parts` part: a copy of the source bytes, or a Stream for a converted tensor."""
        if self.how in ("copy", "f32"):
            return (str(self.path), self.offset, self.bytes)
        return Stream(self.bytes, self.chunks())

    def chunks(self):
        """The pack bytes of a converted tensor, yielded lazily."""
        raw = self.ck.raw(self.src)
        values = S._bf16_to_f32(raw.view("<u2")) if self.dtype == "BF16" else raw.view("<f4").astype(np.float32, copy=False)
        if self.how == "widen":
            yield values.astype("<f4").tobytes()
        elif self.how == "ssm_a":
            with np.errstate(over="ignore"):
                a = -np.exp(values.astype(np.float32))
            if not np.isfinite(a).all():
                _error(f"{self.src}: -exp(A_log) is not finite")
            yield a.astype("<f4").tobytes()
        elif self.how == "conv":
            yield values.astype("<f4").tobytes()
        else:
            _error(f"{self.name}: unknown conversion {self.how!r}")


def _check_source(spec: N.TensorSpec, info) -> str:
    """Validate one source tensor against its spec; returns the conversion `how` the bytes actually need."""
    path, off, dtype, shape, nbytes = info
    want = spec.source_shape
    if tuple(int(d) for d in shape) != want:
        _error(f"{spec.source}: shape {list(shape)}, expected {list(want)} ({spec.name})")
    if dtype not in ("BF16", "F32"):
        _error(f"{spec.source}: {dtype}; the checkpoint's float tensors are BF16 or F32")
    if spec.how == "copy":
        if dtype != "BF16":
            _error(f"{spec.source}: {dtype}; {spec.name} is stored BF16 from BF16")
        how = "copy"
    elif spec.how == "f32":
        how = "f32" if dtype == "F32" else "widen"
    else:   # widen, ssm_a, conv
        how = spec.how
    need = int(np.prod(want)) * (2 if dtype == "BF16" else 4)
    if nbytes != need:
        _error(f"{spec.source}: {nbytes} bytes for {list(shape)} of {dtype}, expected {need}")
    return how


def _expert_job(args):
    """NVFP4 blobs of a run of experts of one MoE layer: per expert [up | down] blocks, tail, pad. Returns a message
    string on a bad value."""
    layer, batch, ff, hidden, pad = args
    out = []
    for e, up_path, up_off, down_path, down_off in batch:
        blocks, scales = [], []
        for path, off, rows, cols in ((up_path, up_off, ff, hidden), (down_path, down_off, hidden, ff)):
            u = np.fromfile(path, dtype="<u2", count=rows * cols, offset=off)
            if u.size != rows * cols:
                return f"layer {layer} expert {e}: read {u.size} of {rows * cols} values of {path}"
            x = S._bf16_to_f32(u).reshape(rows, cols)
            if not np.isfinite(x).all():
                return f"layer {layer} expert {e}: a non-finite value in {path}"
            gs = Q.fp4q_global(float(np.abs(x).max()))
            codes, sc = Q.fp4q_rows(x, gs)
            blocks.append(nvfp4_rows(codes, sc).tobytes())
            scales.append(gs)
        out.append(b"".join(blocks) + np.array([scales[0], scales[0], scales[1], 0.0], dtype="<f4").tobytes() + bytes(pad))
    return b"".join(out)


class Experts:
    """The `experts` section and `experts.layout`: the MoE layers' routed experts as NVFP4 [up | down] blobs."""

    def __init__(self, ck: C.Checkpoint, g: N.Geometry):
        self.ck, self.g = ck, g
        self.sources: dict[str, tuple[str, int]] = {}
        found = {}
        for name, info in ck.t.items():
            m = N.EXPERT_RE.match(name)
            if m:
                found[(int(m.group(1)), int(m.group(2)), m.group(3)[:-len("_proj")])] = (name, info)
        for l in g.moe_layers:
            for e in range(g.expert_count):
                for role, rows, cols in (("up", g.expert_ff, g.hidden), ("down", g.hidden, g.expert_ff)):
                    key = (l, e, role)
                    if key not in found:
                        _error(f"missing routed expert tensor backbone.layers.{l}.mixer.experts.{e}.{role}_proj.weight")
                    name, (path, off, dtype, shape, nbytes) = found.pop(key)
                    if dtype != "BF16" or tuple(int(d) for d in shape) != (rows, cols):
                        _error(f"{name}: {dtype} {list(shape)}, expected BF16 [{rows}, {cols}]")
                    if nbytes != rows * cols * 2:
                        _error(f"{name}: {nbytes} bytes, expected {rows * cols * 2}")
                    self.sources[name] = (str(path), off)
        if found:
            _error("unexpected routed expert tensors: " + ", ".join(sorted(n for n, _ in found.values())[:8]))
        self.total = g.experts_total

    def jobs(self):
        g = self.g
        for l in g.moe_layers:
            for e0 in range(0, g.expert_count, EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(e0 + EXPERTS_PER_JOB, g.expert_count)):
                    up = self.sources[f"backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"]
                    down = self.sources[f"backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"]
                    batch.append((e, up[0], up[1], down[0], down[1]))
                yield (l, batch, g.expert_ff, g.hidden, g.expert_pad)

    def chunks(self, pool, depth: int = 8):
        for b in S.bounded_imap(pool, _expert_job, self.jobs(), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b

    def layout_text(self) -> bytes:
        return N.expert_layout_text(self.g)


class Plan:
    """All non-expert `gguf` tensors (validated against the contract) and the routed experts of one checkpoint."""

    def __init__(self, ck: C.Checkpoint):
        self.ck = ck
        self.g = N.Geometry.from_config(ck.config)
        self.experts = Experts(ck, self.g)
        specs = N.expected_tensors(self.g)
        by_src = {s.source: s for s in specs}
        if len(by_src) != len(specs):
            _error("the pack contract names a source tensor twice")
        unknown = sorted(set(ck.t) - set(by_src) - set(self.experts.sources))
        if unknown:
            _error("the checkpoint holds tensors this converter does not map: " + ", ".join(unknown[:8])
                   + (f" (+{len(unknown) - 8} more)" if len(unknown) > 8 else ""))
        missing = sorted((set(by_src) | set(self.experts.sources)) - set(ck.t))
        if missing:
            _error("the checkpoint lacks tensors the pack needs: " + ", ".join(missing[:8])
                   + (f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""))
        self.tensors: dict[str, Tensor] = {}
        self.order: list[str] = []
        for src in ck.order:
            spec = by_src.get(src)
            if spec is None:
                continue
            info = ck.t[src]
            t = Tensor(ck, spec, info, _check_source(spec, info))
            self.tensors[spec.name] = t
            self.order.append(spec.name)
        want = {s.name for s in specs}
        if set(self.tensors) != want or len(self.order) != len(specs):
            _error("the checkpoint's non-expert tensors do not match the pack contract (missing: "
                   + ", ".join(sorted(want - set(self.tensors))[:8]) + ")")
        self.how_counts = Counter(t.how for t in self.tensors.values())

    def records(self) -> list[dict]:
        """Conversion records of the tensors that are not copied bit for bit (for meta.conversions)."""
        out = []
        for name in self.order:
            t = self.tensors[name]
            if t.how in ("copy", "f32"):
                continue
            raw = t.ck.raw(t.src)
            rec = {"name": name, "shard": t.path.name, "src_type": t.dtype, "dst_type": t.form,
                   "method": ("f32 as stored" if t.how == "widen" and t.dtype == "F32" else METHODS[t.how]),
                   "source_sha256": hashlib.sha256(raw).hexdigest()}
            if t.how in ("widen", "conv"):
                rec.update(exact=True, max_abs_err=0.0)
            out.append(rec)
        return out


def model_kv(ck: C.Checkpoint, name: str, g: N.Geometry) -> dict:
    """The pack's `gguf_kv`: geometry, sampling defaults, tokenizer metadata and chat template, license and base model."""
    import tokenizer as TK
    d = ck.dir
    card = C.front_matter(d / "README.md")
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) \
        if (d / "generation_config.json").is_file() else {}
    kv = {"general.architecture": ARCH, "general.type": "model"}
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    if "license_name" in card:
        kv["general.license.name"] = card["license_name"]
    if "license_link" in card:
        kv["general.license.link"] = card["license_link"]
    bases = card.get("base_model") or []
    bases = [bases] if isinstance(bases, str) else bases
    if bases:
        kv["general.base_model.count"] = len(bases)
        for i, b in enumerate(bases):
            org, _, repo = b.rpartition("/")
            kv[f"general.base_model.{i}.name"] = repo.replace("-", " ")
            if org:
                kv[f"general.base_model.{i}.organization"] = org
            kv[f"general.base_model.{i}.repo_url"] = f"https://huggingface.co/{b}"
    kv.update(N.SAMPLING)
    for key, meta_key, cast in (("temperature", "general.sampling.temp", C.f32), ("top_p", "general.sampling.top_p", C.f32),
                                ("top_k", "general.sampling.top_k", int)):
        if key in gen:
            kv[meta_key] = cast(gen[key])
    kv.update(g.geometry_kv())
    kv["general.file_type"] = N.NVFP4_TYPE_ID
    kv["general.quantization_version"] = 2
    kv.update(C.tokenizer_kv(ck, N.PRE_NAME, TK.NEMOTRON_H_SPLIT))
    # the server's chat dialect for this architecture (a Qwen-style class; serve/models): never qwen4's Python encoder
    kv["tokenizer.chat_protocol"] = "nemotron"
    # the tokenizer config's eos_token is one id; generation_config lists the full stop set (e.g. </s> and <|im_end|>).
    # The scalar tokenizer.ggml.eos_token_id stays what tokenizer_config says; this key is the generation config's list.
    eos = gen.get("eos_token_id", ck.config.get("eos_token_id"))
    if eos is not None:
        ids = sorted({int(x) for x in (eos if isinstance(eos, list) else [eos])})
        if len(ids) > 1 or "tokenizer.ggml.eos_token_id" not in kv or ids[0] != kv["tokenizer.ggml.eos_token_id"]:
            kv["tokenizer.ggml.eos_token_ids"] = ids
    return kv


def license_record(kv: dict) -> dict:
    """The model's license as the pack records it: OpenMDW 1.1 (from the model card; the HF directory has no LICENSE
    file, so no text is embedded -- the URL is the license)."""
    lic = {"id": kv.get("general.license.name", "openmdw-1.1"),
           "name": "OpenMDW License Agreement, version 1.1",
           "url": kv.get("general.license.link", "https://openmdw.ai/license/1-1/")}
    if kv.get("general.quantized_by"):
        lic["quantized_by"] = kv["general.quantized_by"]
    return lic


def open_checkpoint(d) -> C.Checkpoint:
    """The reader for a checkpoint directory: the usual `model-NNNNN-of-NNNNN.safetensors` shards, or a single
    `model.safetensors` (a small reference-built checkpoint)."""
    d = pathlib.Path(d)
    if (d / "model.safetensors").is_file() and not list(d.glob("model-*-of-*.safetensors")):
        return C.Checkpoint(d, single=True)
    return C.Checkpoint(d)


def build(a, Job, fingerprint, die) -> None:
    """The converter (`--checkpoint DIR --out PACK.basalt`). Streams: the gguf matrices are copied from the shard
    offsets, the 23 x 128 experts are rounded one expert at a time on `--workers` processes."""
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = open_checkpoint(a.checkpoint)
        plan = Plan(ck)
        name = a.name or DEFAULT_NAME
        kv = model_kv(ck, name, plan.g)
    except S.ConvertError as e:
        die(str(e))
    g = plan.g
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            t = time.time()
            parts, names = [], []
            for n in plan.order:
                parts.append(plan.tensors[n].part())
                names.append(n)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            t = time.time()
            job.chunks("experts", plan.experts.chunks(pool))
            if w.entries[-1][2] != g.experts_total:
                raise S.ConvertError(f"experts: {w.entries[-1][2]} bytes written, {g.experts_total} planned")
            job.bytes("experts.layout", plan.experts.layout_text())
            tens = {}
            for n, off in zip(names, offs):
                tt = plan.tensors[n]
                tens[n] = {"type": tt.form, "type_id": tt.type_id, "shape": list(tt.ne), "bytes": tt.bytes, "offset": off}
            used = {k: v for k, v in sorted(plan.how_counts.items())}
            meta = {
                "format": "stralith",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": False, "tensors": plan.records()},
                "license": license_record(kv),
                "hf_config": ck.config,
                "geometry": {k[len(N.P):]: v for k, v in kv.items() if k.startswith(N.P)},
                "experts": {
                    "format": "nvfp4", "count": g.expert_count, "used": g.expert_used, "ff": g.expert_ff,
                    "hidden": g.hidden, "layers": len(g.moe_layers), "blob_bytes": g.expert_blob,
                    "total_bytes": g.experts_total, "roles": ["up", "down"], "layout": "nemotron_h v1",
                    "tail": "FP32 {s_up, s_up, s_down, 0} per expert: the engine's Relu2 path splits the up rows into "
                            "gate/up halves that share s_up; down uses tail[2]",
                },
                "checkpoint": {
                    "dir": ck.dir.name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "tokenizer_sha256": hashlib.sha256((ck.dir / "tokenizer.json").read_bytes()).hexdigest(),
                    "dense": {
                        "form": "matrices BF16 as stored; norms, conv1d weight/bias, ssm_dt.bias, ssm_d, ssm_a and "
                                "exp_probs_b.bias F32; ssm_a = -exp(A_log) in float32; conv1d weight rows "
                                "[channel][tap] (meta shape [conv_kernel, conv_channels])",
                        "stored <- source": dict(sorted(plan.how_counts.items())),
                        "transforms": {k: METHODS[k] for k in sorted(used) if k in METHODS},
                    },
                    "experts": {
                        "format": "nvfp4",
                        "count": g.expert_count, "used": g.expert_used, "ff": g.expert_ff, "layers": len(g.moe_layers),
                        "blob_bytes": g.expert_blob, "total_bytes": g.experts_total,
                        "source": "the checkpoint's BF16 mixer.experts.{e}.{up,down}_proj.weight, rounded once: per "
                                  "matrix the tensor scale amax / (6 x 448), per 16 values the UE4M3 scale of least "
                                  "squared error among half to four times amax / 6, E2M1 to nearest "
                                  "(checkpoint_qwen35.fp4q_rows)",
                        "repack": "codes and scales in Stralith's 36-byte blocks of 64 values "
                                  "(checkpoint_experts.nvfp4_rows); up then down then the tail; zero-padded to 144",
                        "tail": "FP32 {s_up, s_up, s_down, 0}",
                    },
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")

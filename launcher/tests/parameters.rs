use serde_json::{Value, json};
use std::fs;
use stralith_launcher::{
    config::Profile,
    parameters::{FIELDS, Kind, Preset},
    recommend::{COMMON_OPTIONS, HostSpec, recommend},
};

fn setup() -> (tempfile::TempDir, Profile, Value) {
    let temp = tempfile::tempdir().unwrap();
    let data = json!({"version":2,"server":{"host":"0.0.0.0","port":8080,"thinking-temperature":0.9},
        "engine":{"max-context":16384,"top-p":0.95},"models":[
        {"alias":"A","model":"test.basalt","unrelated":{"sample":[1,2]},"temperature":0.7,"max-context":32768,"grammar":false,"top_k":5},
        {"alias":"B","model":"other.basalt","temperature":0.3}
    ]});
    let path = temp.path().join("settings.json");
    fs::write(&path, format!("\u{feff}{data}\r\n")).unwrap();
    fs::write(temp.path().join("test.basalt"), "mock").unwrap();
    let p = Profile::read(&path).unwrap();
    (temp, p, data)
}
#[test]
fn edit_roundtrip_and_backup() {
    let (_temp, p, mut expected) = setup();
    let before = fs::read(&p.path).unwrap();
    assert_eq!(p.overrides(0, "top-p"), (String::new(), "0.95".into()));
    assert_eq!(p.overrides(0, "top-k").0, "5");
    let backup = p
        .save_parameters(
            0,
            &[
                ("temperature", "0.25".into()),
                ("max-context", "".into()),
                ("grammar", "true".into()),
                ("top-k", "10".into()),
                ("reasoning-effort", "high".into()),
                ("kv", "int8".into()),
                ("prefill", "auto:8192".into()),
                ("gpu", "0".into()),
            ],
        )
        .unwrap()
        .unwrap();
    assert_eq!(fs::read(&backup).unwrap(), before);
    assert!(backup.starts_with(p.root().join("backups/config/launcher")));
    expected["models"][0]
        .as_object_mut()
        .unwrap()
        .remove("max-context");
    for (key, value) in [
        ("temperature", json!(0.25)),
        ("grammar", json!(true)),
        ("top_k", json!(10)),
        ("reasoning-effort", json!("high")),
        ("kv", json!("int8")),
        ("prefill", json!("auto:8192")),
        ("gpu", json!("0")),
    ] {
        expected["models"][0][key] = value;
    }
    let text = fs::read_to_string(&p.path).unwrap();
    assert!(text.starts_with('\u{feff}') && text.ends_with("\r\n"));
    assert_eq!(
        serde_json::from_str::<Value>(text.trim_start_matches('\u{feff}')).unwrap(),
        expected
    );
    let after = Profile::read(&p.path).unwrap();
    assert_eq!(after.models[0].context, "16384");
    assert_eq!(after.models[0].kv, "INT8");
    assert_eq!(
        after.runtime(0, false).unwrap()["models"][0],
        expected["models"][0]
    );
}
#[test]
fn invalid_edit_is_not_partially_written() {
    let (_temp, p, _) = setup();
    let before = fs::read(&p.path).unwrap();
    for (key, bad) in [
        ("top-p", "0"),
        ("relaxed-drafting", "0"),
        ("kv-pool", "false"),
        ("top-k", "-2"),
        ("temperature", "NaN"),
        ("temperature", "-1"),
        ("max-context", "1.5"),
        ("repetition-penalty", "0"),
        ("max-running", "65"),
        ("penalty-last-n", "4097"),
        ("gpu", "0,"),
        ("prefill", "auto:0"),
        ("grammar", "yes"),
        ("video-max-tokens", "63"),
        ("reasoning-effort", "nope"),
        ("model", "other.basalt"),
        ("alias", "C"),
        ("kv", "q4_0"),
        ("kv", "fp8"),
        ("gpu-mode", "tensor"),
        ("gpu-share", "3,0"),
        ("rope-scaling", "nope"),
        ("adapt-decay", "0"),
        ("expert-profile-save-every", "-1"),
        ("control-vector-layer-range", "1"),
    ] {
        assert!(
            p.save_parameters(0, &[("top-k", "10".into()), (key, bad.into())])
                .is_err(),
            "accepted {key} {bad}"
        );
    }
    assert!(
        p.save_parameters(0, &[("kv", "k8v4".into()), ("kv-resident", "20480".into())])
            .is_err()
    );
    assert_eq!(fs::read(&p.path).unwrap(), before);
    assert!(!p.root().join("backups").exists());
}
#[test]
fn no_op_and_external_changes() {
    let (_temp, p, _) = setup();
    assert!(
        p.save_parameters(0, &[("top-p", "".into()), ("temperature", "0.7".into())])
            .unwrap()
            .is_none()
    );
    assert!(!p.root().join("backups").exists());
    p.save_parameters(1, &[("temperature", "0.9".into())])
        .unwrap();
    let newer = fs::read(&p.path).unwrap();
    assert!(
        p.save_parameters(0, &[("temperature", "1".into())])
            .is_err()
    );
    assert_eq!(fs::read(&p.path).unwrap(), newer);
}
#[test]
fn field_list_is_unique() {
    let mut keys = std::collections::BTreeSet::new();
    for field in FIELDS.iter().flat_map(|group| group.iter()) {
        assert!(keys.insert(field.key));
    }
    assert_eq!(keys.len(), 96);
}

#[test]
fn expanded_fields_validate_and_cover_the_cleaned_model() {
    let field = |key: &str| {
        FIELDS
            .iter()
            .flat_map(|group| group.iter())
            .find(|f| f.key == key)
            .unwrap_or_else(|| panic!("missing field {key}"))
    };
    assert_eq!(field("gpu-share").parse("3,1").unwrap(), json!("3,1"));
    assert!(field("top-k").parse("-1").is_ok()); // the server's request default: -1 = off
    assert!(field("gpu").parse("all").is_ok());
    assert!(field("gpu").parse("0,1").is_ok());
    for bad in ["0,0", "0,1,2,3,4,5,6,7,8", "0,"] {
        assert!(field("gpu").parse(bad).is_err(), "gpu accepted {bad}");
    }
    for bad in ["3", "3,0", "3,-1", "3,NaN", "1,2,3,4,5,6,7,8,9", ""] {
        assert!(
            field("gpu-share").parse(bad).is_err(),
            "gpu-share accepted {bad}"
        );
    }
    assert_eq!(
        field("control-vector-layer-range").parse("1 39").unwrap(),
        json!([1, 39])
    );
    assert_eq!(
        field("control-vector-layer-range").parse("[1,39]").unwrap(),
        json!([1, 39])
    );
    for bad in ["1", "1 2 3", "1 2147483648", "39 1", "-2147483649 2"] {
        assert!(
            field("control-vector-layer-range").parse(bad).is_err(),
            "layer range accepted {bad}"
        );
    }
    for good in ["cvec.bin:1.0", "a.bin:1.0,b.bin:0.5", "C:/x/v.gguf:-1.5"] {
        assert!(field("control-vector-scaled").parse(good).is_ok(), "{good}");
    }
    for bad in [
        "value",
        "cvec.bin",
        ":1.0",
        "cvec.bin:",
        "cvec.bin:NaN",
        "cvec.bin:1e40",
        "cvec.bin:1.0,",
        "cvec.bin:1x",
    ] {
        assert!(
            field("control-vector-scaled").parse(bad).is_err(),
            "scaled control vector accepted {bad}"
        );
    }
    for good in ["per-layer", "single:0", "single:39"] {
        assert!(field("cvec-dir").parse(good).is_ok(), "{good}");
    }
    for bad in ["value", "single:-1", "single:x", "single:2147483648"] {
        assert!(
            field("cvec-dir").parse(bad).is_err(),
            "cvec-dir accepted {bad}"
        );
    }
    for key in [
        "expert-profile",
        "expert-profile-save",
        "shared-expert-arena",
        "control-vector",
        "conversation-cache-dir",
    ] {
        assert!(field(key).parse("value").is_ok(), "{key}");
    }
    for (key, good, bad) in [
        ("mtp-window", "0", "-1"),
        ("mtp-window", "2147483647", "2147483648"),
        ("mtp-max-t", "8", "-1"),
        ("vram-segment-mib", "64", "63"),
        ("peer-reserve-mib", "600", "-1"),
        ("peer-adapt-swaps", "-1", "-2"),
        ("conversation-cache-disk-min-tokens", "0", "-1"),
        ("expert-profile-save-every", "0", "-1"),
        ("adapt-decay", "0.7", "0"),
        ("spec", "0", "-1"),
        ("spec", "256", "257"),
        ("ple-inflight", "1", "0"),
        ("ple-inflight", "1024", "1025"),
        ("max-context", "1", "0"),
        ("max-context", "2147483639", "2147483640"),
        ("pool-workers", "0", "-1"),
        ("max-running", "64", "65"),
        ("short-read", "0", "-1"),
        ("temperature", "0", "-1"),
        ("temperature", "3.4e38", "3.5e38"),
        ("top-p", "1", "1.0001"),
        ("top-p", "0.5", "1e-50"),
        ("resident-budget-gib", "17179869183", "17179869184"),
        ("rope-scale", "0", "0.5"),
        ("rope-scale", "1", "-1"),
        ("rope-freq-base", "0", "1"),
        ("rope-freq-base", "1.01", "0.5"),
        ("rope-freq-scale", "0", "-0.1"),
        ("yarn-orig-ctx", "0", "0.5"),
        ("yarn-orig-ctx", "1", "-1"),
        ("yarn-ext-factor", "-1", "-1.1"),
        ("yarn-attn-factor", "0.5", "0"),
        ("yarn-beta-fast", "0.5", "0"),
        ("yarn-beta-slow", "0.5", "-1"),
    ] {
        assert!(field(key).parse(good).is_ok(), "{key} accepts {good}");
        assert!(field(key).parse(bad).is_err(), "{key} rejects {bad}");
    }
    let Kind::Choice(kv) = field("kv").kind else {
        panic!("kv is not a choice");
    };
    assert_eq!(kv, &["fp16", "int8", "nvfp4", "k8v4", "k8v5"]);
    let Kind::Choice(script) = field("script-filter").kind else {
        panic!("script-filter is not a choice");
    };
    assert!(script.contains(&"ban-latin"));
}

#[test]
fn gpu_mode_and_share_must_match_the_gpu_count() {
    let (_temp, profile, _) = setup();
    let changes = |pairs: &[(&'static str, &'static str)]| {
        pairs
            .iter()
            .map(|(k, v)| (*k, v.to_string()))
            .collect::<Vec<_>>()
    };
    for bad in [
        vec![("gpu", "0,1")],
        vec![("gpu", "0"), ("gpu-mode", "peer")],
        vec![("gpu", "0"), ("gpu-share", "1")],
        vec![("gpu", "0,1"), ("gpu-mode", "peer"), ("gpu-share", "1,2,3")],
        vec![("gpu", "0,1,2,3,4"), ("gpu-mode", "peer")],
    ] {
        assert!(
            profile.save_parameters(0, &changes(&bad)).is_err(),
            "accepted {bad:?}"
        );
    }
    profile
        .save_parameters(
            0,
            &changes(&[("gpu", "0,1"), ("gpu-mode", "peer"), ("gpu-share", "3,1")]),
        )
        .unwrap();
    let saved = Profile::read(&profile.path).unwrap();
    assert_eq!(
        saved.runtime(0, false).unwrap()["models"][0]["gpu-mode"],
        "peer"
    );
}

#[test]
fn hardware_recommendations_and_common_values_are_valid_fields() {
    let gib = 1024 * 1024 * 1024u64;
    let details = json!({
        "hardware": {
            "ram_total": 32 * gib,
            "gpus": [{"index": 0, "mem_total": 16 * gib}]
        },
        "hardware_static": {
            "cpu_name": "AMD Ryzen 7 9700X 8-Core Processor",
            "cores": 8,
            "threads": 16,
            "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 5070 Ti"}]
        }
    });
    let host = HostSpec::from_details(&details).unwrap();
    let recs = recommend(&host);
    assert_eq!(recs.len(), 6);
    let field = |key: &str| {
        FIELDS
            .iter()
            .flat_map(|group| group.iter())
            .find(|f| f.key == key)
            .unwrap_or_else(|| panic!("missing field {key}"))
    };
    for rec in &recs {
        assert!(
            field(rec.key).parse(&rec.value).is_ok(),
            "recommendation {}={} is not valid",
            rec.key,
            rec.value
        );
    }
    for option in COMMON_OPTIONS {
        let f = field(option.key);
        for &(value, _) in option.values {
            if !value.is_empty() {
                assert!(
                    f.parse(value).is_ok(),
                    "common option {}={} is not valid",
                    option.key,
                    value
                );
            }
        }
    }
}

#[test]
fn presets_only_change_reasoning_and_export_the_request_cap() {
    let (_temp, mut profile, mut expected) = setup();
    let options = Preset::load(&profile).unwrap();
    assert_eq!(options.len(), 4);
    for (preset, (effort, budget, output)) in options.iter().zip([
        ("xhigh", 24576, 65536),
        ("high", 8192, 24576),
        ("medium", 4096, 16384),
        ("medium", 1024, 2048),
    ]) {
        assert_eq!(
            preset.request("B"),
            json!({"model":"B","reasoning_effort":effort,
            "reasoning_budget_tokens":budget,"max_tokens":output})
        );
        let backup = profile
            .save_parameters(1, &preset.edits())
            .unwrap()
            .unwrap();
        let read = |path: &std::path::Path| {
            serde_json::from_str::<Value>(
                fs::read_to_string(path)
                    .unwrap()
                    .trim_start_matches('\u{feff}'),
            )
            .unwrap()
        };
        assert_eq!(read(&backup), expected);
        expected["models"][1]["reasoning-effort"] = json!(effort);
        expected["models"][1]["reasoning-budget-tokens"] = json!(budget);
        assert_eq!(read(&profile.path), expected);
        profile = Profile::read(&profile.path).unwrap();
        assert!(
            profile
                .save_parameters(1, &preset.edits())
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn custom_presets_and_resident_budget_are_validated() {
    let (temp, profile, _) = setup();
    let dir = temp.path().join("presets");
    fs::create_dir(&dir).unwrap();
    let path = dir.join("qwen4-chat.json");
    let mut data: Value = serde_json::from_str(include_str!("../presets/qwen4-chat.json")).unwrap();
    data["quick"]["max_tokens"] = json!(3000);
    fs::write(&path, data.to_string()).unwrap();
    assert_eq!(Preset::load(&profile).unwrap()[3].output, 3000);
    data["quick"]["reasoning_budget_tokens"] = json!(3000);
    fs::write(&path, data.to_string()).unwrap();
    assert!(Preset::load(&profile).is_err());
    for bad in ["0", "-1", "NaN", "inf"] {
        assert!(
            profile
                .save_parameters(0, &[("resident-budget-gib", bad.into())])
                .is_err()
        );
    }
    profile
        .save_parameters(0, &[("resident-budget-gib", "9.5".into())])
        .unwrap();
    assert_eq!(
        Profile::read(&profile.path)
            .unwrap()
            .overrides(0, "resident-budget-gib")
            .0,
        "9.5"
    );
}

#[test]
#[ignore = "Set STRALITH_CONFIG to a v2 profile. Only a temporary copy is written."]
fn real_profile_roundtrip() {
    let source = std::env::var_os("STRALITH_CONFIG").unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("test.json");
    fs::copy(&source, &path).unwrap();
    let original = fs::read(&source).unwrap();
    let p = Profile::read(&path).unwrap();
    let mut keys = std::collections::BTreeSet::new();
    for index in 0..p.models.len() {
        for field in FIELDS.iter().flat_map(|group| group.iter()) {
            let (s, _) = p.overrides(index, field.key);
            if !s.is_empty() {
                field
                    .parse(&s)
                    .unwrap_or_else(|e| panic!("{} {e}", field.key));
                keys.insert(field.key);
            }
        }
    }
    let before = fs::read_to_string(&path).unwrap();
    let mut expected: Value = serde_json::from_str(before.trim_start_matches('\u{feff}')).unwrap();
    let edits = [
        ("temperature", "0.625".into()),
        ("reasoning-budget-tokens", "8192".into()),
        ("max-context", "131072".into()),
        ("pool-workers", "4".into()),
        ("stall-seconds", "90".into()),
    ];
    let saved = p.save_parameters(0, &edits).unwrap().unwrap();
    for (key, value) in edits {
        expected["models"][0][key] = serde_json::from_str(&value).unwrap();
    }
    let after = Profile::read(&path).unwrap();
    assert_eq!(after.models[0].context, "131072");
    let file = fs::read_to_string(&path).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(file.trim_start_matches('\u{feff}')).unwrap(),
        expected
    );
    assert_eq!(fs::read(saved).unwrap(), original);
    assert_eq!(fs::read(&source).unwrap(), original);
    println!(
        "{} models, {} distinct parameter keys checked",
        p.models.len(),
        keys.len()
    );
}

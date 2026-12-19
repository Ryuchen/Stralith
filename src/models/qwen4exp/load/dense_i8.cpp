#ifdef STRALITH_LOCAL
#include <cstdlib>
#include "../../../../stralith/lora.hpp"
#endif
// src/models/qwen4exp/load/dense_i8.cpp - see dense_i8.hpp.
#include "dense_i8.hpp"

#include "stralith/core/loader.hpp"
#include "stralith/core/weights.hpp"
#include "stralith/kernels/native_mmvq.hpp"
#include "stralith/models/qwen4exp/decode/native_dense.hpp"

namespace stralith::models::qwen4exp {

bool DenseI8::place(const stralith::core::ModelFile& mf, stralith::core::WeightTable& wt, uint8_t* block, int64_t lb, int64_t le,
                    bool outside, int dev, void* q8_1, stralith::core::LoadPlan& reads, std::string& err) const {
    const stralith::core::FileRange r = mf.range(section_);
#ifdef STRALITH_LOCAL
    if (section_ == "dense_i8" && std::getenv("STRALITH_OVERLAY") && r.offset != 0) {
        err = "Stralith overlay was not mapped";
        return false;
    }
    if (!stralith::load(err)) return false;
#endif
    if (r.empty()) {
        err = "dense_i8: the pack has no " + section_ + " section";
        return false;
    }
    const int file = reads.file(r.path);
    for (const Placed& p : place_plan(lb, le, outside)) {
        const Tensor& t = *p.t;
        const stralith::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = "dense_i8: " + t.name + " is in the dense index but not in the weight table";
            return false;
        }
        if (ref->ne0 != (int64_t) t.in || ref->ne1 != (int64_t) t.out || t.in % 128 != 0 || t.out % 128 != 0) {
            err = "dense_i8: " + t.name + " is " + std::to_string(t.out) + " x " + std::to_string(t.in) + " in the index, " +
                  std::to_string(ref->ne1) + " x " + std::to_string(ref->ne0) + " in the model";
            return false;
        }
        uint8_t* codes = block + p.at;
        uint8_t* scales = codes + t.codes_bytes();
        stralith::core::LoadItem c;
        c.file = file;
        c.off = r.offset + t.offset;
        c.bytes = t.in * t.out;
        c.dev = codes;
        c.device = dev;
        reads.add(c);
        stralith::core::LoadItem sc = c;
        sc.off = r.offset + t.scales_offset;
        sc.bytes = t.out * 4;
        sc.dev = scales;
        reads.add(sc);
        wt.set_i8(t.name, codes, scales);
        // decode reads the same copy as a native matrix of the int8-row form, the scales right after the codes
        if (q8_1 != nullptr && stralith::core::NativeDense::projection_name(t.name) &&
            !wt.set_native(t.name, codes, stralith::kernels::kNativeI8Row, q8_1)) {
            err = "dense_i8: " + t.name + " also has GGUF blocks loaded";
            return false;
        }
    }
    return true;
}

}  // namespace stralith::models::qwen4exp

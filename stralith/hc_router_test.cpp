// Compare the three router outputs byte-for-byte on the local SM120 build.
#include "stralith/kernels/bf16_gemv.hpp"
#include "stralith/kernels/native_mmvq.hpp"
#include <cuda_runtime_api.h>
#include <bit>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

static void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

int main() {
    using namespace stralith::kernels;
    constexpr int width = 2048, experts = 256, max_t = 8;
    constexpr int qbytes = width / 32 * 36;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> sample(-1, 1);
    std::vector<uint16_t> w((experts + 1) * width);
    std::vector<float> x(max_t * width);
    cudaStream_t stream, side;
    check(cudaStreamCreate(&stream));
    check(cudaStreamCreate(&side));
    uint16_t* weights;
    float* input;
    check(cudaMalloc((void**)&weights, w.size() * 2));
    check(cudaMalloc((void**)&input, x.size() * 4));
    for (int trial = 0; trial < 5; ++trial) {
        for (auto& v : w) v = uint16_t(std::bit_cast<uint32_t>(sample(rng)) >> 16);
        for (auto& v : x) v = trial == 0 ? 0.f : sample(rng);
        check(cudaMemcpy(weights, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
        check(cudaMemcpy(input, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        auto* gate = weights + experts * width;
        for (int t = 1; t <= max_t; ++t) {
            const int bytes = t * ((experts + 1) * 4 + qbytes);
            std::vector<unsigned char> reference(bytes);
            for (int fused = 0; fused <= 1; ++fused) {
                float* logits;
                check(cudaMalloc((void**)&logits, bytes));
                check(cudaMemsetAsync(logits, fused ? 0x55 : 0xaa, bytes, stream));
                float* shared = logits + t * experts;
                void* q8 = shared + t;
                if (fused) {
                    check(cudaStreamSynchronize(stream));  // finish sentinel fill before the fork
                    a3b_router_q8(input, weights, logits, gate, shared, q8, t, stream, side);
                    check(cudaStreamSynchronize(side));
                } else {
                    bf16_gemv_fp32_mmvf_pair(input, width, weights, logits, experts, experts,
                                             gate, shared, 1, 1, width, t, stream);
                    native_quantize_q8_1(input, q8, width, t, stream);
                }
                check(cudaStreamSynchronize(stream));
                std::vector<unsigned char> result(bytes);
                check(cudaMemcpy(result.data(), logits, bytes, cudaMemcpyDeviceToHost));
                check(cudaFree(logits));
                if (!fused) reference = result;
                else if (result != reference) {
                    std::fprintf(stderr, "Mismatch trial %d T=%d\n", trial, t);
                    return 1;
                }
            }
        }
    }
    check(cudaFree(weights));
    check(cudaFree(input));
    check(cudaStreamDestroy(side));
    check(cudaStreamDestroy(stream));
    std::puts("PASS 40 router, shared gate and Q8 byte comparisons");
}

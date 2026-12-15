// Standalone GPU parity test. STRALITH_LORA points at a packed ZhStyle adapter.
#include "lora.cu"
#include <cmath>

template<class X, class Y>
bool check(int l, stralith::Projection p) {
    const auto w = stralith::pairs[l][p];
    if (!w.a) return false;
    std::vector<float> weights(w.rank * (w.in + w.out));
    if (cudaMemcpy(weights.data(), w.a, weights.size()*4, cudaMemcpyDeviceToHost)) return false;
    X* x = nullptr;
    Y* y = nullptr;
    constexpr int rows = 3;
    if (cudaMallocManaged(&x, rows*w.in*sizeof(X)) || cudaMallocManaged(&y, rows*w.out*sizeof(Y))) return false;
    for (int j = 0; j < rows*w.in; ++j) x[j] = X(float(j % 37 - 18) / 16);
    for (int j = 0; j < rows*w.out; ++j) y[j] = Y(0.125f);
    stralith::launch(l, p, x, y, rows, nullptr);
    if (cudaDeviceSynchronize()) return false;
    bool changed = false;
    for (int t = 0; t < rows; ++t) {
        std::vector<double> ax(w.rank);
        for (int i = 0; i < w.rank; ++i)
            for (int j = 0; j < w.in; ++j)
                ax[i] += double(weights[i*w.in+j]) * float(x[t*w.in+j]);
        for (int j = 0; j < w.out; ++j) {
            double expected = 0.125;
            for (int i = 0; i < w.rank; ++i)
                expected += ax[i] * weights[w.rank*w.in+i*w.out+j];
            float actual = float(y[t*w.out+j]);
            changed |= actual != 0.125f;
            double tolerance = 2e-6 + (sizeof(Y) == 2 ? 0.004 : 1e-5) * std::abs(expected);
            if (!(std::abs(expected-actual) <= tolerance)) return false;
        }
    }
    cudaFree(x);
    cudaFree(y);
    return changed;
}

int main() {
    std::string err;
    if (!stralith::load(err)) return 1;
    for (int l = 3; l < 40; l += 4)
        for (auto p : {stralith::Q, stralith::K, stralith::V, stralith::O})
            if (!check<float,float>(l,p) || !check<__half,float>(l,p) || !check<__half,__nv_bfloat16>(l,p)) {
                fprintf(stderr, "FAIL layer %d projection %d\n", l, int(p));
                return 1;
            }
    puts("PASS 40 ZhStyle QSA projections x 3 precision paths");
}

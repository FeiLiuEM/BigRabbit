import argparse
import ctypes
import subprocess
import tempfile
from pathlib import Path

from bigrabbit.kernel import ggml_cpu


SOURCE = r"""
#include "bigrabbit/cpu_kernels.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

extern "C" int check(const br_ggml_cpu_api *api, int repeats) {
    api->init();
    printf("variant=%s\n", api->name);
    constexpr int R = BR_GGML_DOT_ROWS;
    std::mt19937 rng(206);
    for (int type : {17, 22, 18, 21, 12}) {
        for (int k : {512, 2048, 6656, 10752, 13056, 15360}) {
            br_ggml_row_kernel q{};
            int rc = api->row_kernel(type, k, &q);
            printf("%s K=%d multi=%s\n", api->type_name(type), k, q.vec_dot_rows ? "yes" : "no");
            if (rc != BR_GGML_OK) return rc;
            std::vector<uint8_t> w(q.row_bytes), acts(R * q.act_row_bytes);
            for (auto &b : w) b = rng();
            for (size_t p = 0; p < w.size(); p += q.row_bytes / (k / 256)) {
                // Keep the FP16 scale headers positive and finite, including Q4_K's minimum.
                w[p + 1] = 0x18 + rng() % 8;
                if (type == 12) w[p + 3] = 0x19;
            }
            std::vector<float> src(k);
            std::array<const void *, R> y;
            for (int i = 0; i < R; ++i) {
                for (auto &v : src) v = std::uniform_real_distribution<float>(-1, 1)(rng);
                auto dst = acts.data() + i * q.act_row_bytes;
                q.from_float(src.data(), dst, k);
                y[i] = dst;
            }
            std::shuffle(y.begin(), y.end(), rng);
            for (int duplicate : {0, 1}) {
                if (duplicate) y[1] = y[0];
                for (int n = 1; n <= R; ++n) {
                    auto single = [&](float *s) {
                        for (int j = 0; j < n; ++j)
                            q.vec_dot(k, s + j, 0, w.data(), 0, y[j], 0, 1);
                    };
                    auto multi = [&](float *s) {
                        if (q.vec_dot_rows) q.vec_dot_rows(k, n, s, w.data(), y.data());
                        else single(s);
                    };
                    std::array<float, 3 * R> ref, out;
                    ref.fill(-1234567.0f);
                    out = ref;
                    single(ref.data() + R);
                    multi(out.data() + R);
                    for (int j = 0; j < 3 * R; ++j) {
                        if (out[j] != ref[j]) {
                            printf("rows=%d duplicate=%d index=%d expected=%.9g got=%.9g\n",
                                   n, duplicate, j - R, ref[j], out[j]);
                            return 1;
                        }
                    }
                    if (repeats <= 0 || duplicate || !q.vec_dot_rows) continue;
                    auto time_ns = [&](auto fn) {
                        using namespace std::chrono;
                        auto start = steady_clock::now();
                        for (int j = 0; j < repeats; ++j) fn(out.data() + R);
                        return duration<double, std::nano>(steady_clock::now() - start).count() / repeats;
                    };
                    double a = time_ns(single), b = time_ns(multi);
                    printf("rows=%d single_ns=%.1f multi_ns=%.1f speedup=%.3f\n", n, a, b, a/b);
                }
            }
        }
    }
    return 0;
}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench", type=int, nargs="?", const=1000, default=0)
    args = parser.parse_args()
    variant = ggml_cpu.select()
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "check.so"
        subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-x", "c++",
                        "-Ipython/bigrabbit/kernel/csrc/ggml", "-", "-o", lib],
                       input=SOURCE, text=True, check=True)
        check = ctypes.CDLL(str(lib)).check
        check.argtypes = [ctypes.c_void_p, ctypes.c_int]
        raise SystemExit(check(variant.api, args.bench))

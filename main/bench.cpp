// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "bench.h"
#include "chibi_asr/kernels.h"

#include <cstring>

namespace corep4x {

namespace {

struct Bufs {
    int8_t *xq = nullptr;
    float *xs = nullptr;
    uint8_t *wp = nullptr;
    float *wsm = nullptr;  // scale[N], min[N]
    float *out = nullptr;
    int8_t *stg = nullptr;
    ~Bufs() {
        for (void *p : {(void *)xq, (void *)xs, (void *)wp, (void *)wsm, (void *)out, (void *)stg})
            if (p) chibi_asr::free_aligned(p);
    }
};

}  // namespace

BenchResult run_matmul_bench() {
    BenchResult r;
    // The shape of an encoder feed-forward up projection over 1.5 s of audio
    const int T = 40, K = 256, N = 1024;
    const double gmac = (double)T * K * N / 1e9;
    const int ITERS = 10;
    constexpr size_t STG_SZ = 64 * 1024;

    Bufs b;
    b.xq = static_cast<int8_t *>(chibi_asr::alloc_aligned((size_t)T * K, false));
    b.xs = static_cast<float *>(chibi_asr::alloc_aligned((size_t)T * sizeof(float), false));
    b.wp = static_cast<uint8_t *>(chibi_asr::alloc_aligned((size_t)N * K / 2, false));
    b.wsm = static_cast<float *>(chibi_asr::alloc_aligned((size_t)2 * N * sizeof(float), false));
    b.out = static_cast<float *>(chibi_asr::alloc_aligned((size_t)T * N * sizeof(float), false));
    b.stg = static_cast<int8_t *>(chibi_asr::alloc_aligned(STG_SZ, true));
    if (!b.xq || !b.xs || !b.wp || !b.wsm || !b.out || !b.stg) return r;

    std::memset(b.xq, 1, (size_t)T * K);
    std::memset(b.wp, 0x53, (size_t)N * K / 2);
    for (int i = 0; i < T; i++) b.xs[i] = 0.01f;
    for (int i = 0; i < N; i++) {
        b.wsm[i] = 0.01f;
        b.wsm[N + i] = -0.08f;
    }

    {
        const int64_t t0 = chibi_asr::now_us();
        for (int i = 0; i < 64; i++) std::memcpy(b.stg, b.out, STG_SZ);
        const int64_t t1 = chibi_asr::now_us();
        r.psram_copy_mbs = (64.0 * STG_SZ) / (double)(t1 - t0);
    }

    const bool saved_pie = chibi_asr::pie_is_enabled();
    const int saved_thr = chibi_asr::get_num_threads();
    auto q4 = [&]() {
        chibi_asr::matmul_q4_row_packed(b.xq, b.xs, nullptr, T, K, b.wp, b.wsm, b.wsm + N, nullptr, nullptr, N, N,
                                        b.out, N, b.stg, STG_SZ);
    };
    auto timed = [&](int iters) {
        const int64_t t0 = chibi_asr::now_us();
        for (int i = 0; i < iters; i++) q4();
        return (iters * gmac) / ((chibi_asr::now_us() - t0) / 1e6);
    };

    if (saved_pie) {
        alignas(16) int8_t x_sram[256];
        std::memset(x_sram, 1, sizeof(x_sram));
        std::memset(b.stg, 1, 256 * 16 * 2);
        const int CALLS = 20000;
        const double raw_gmac = (double)CALLS * 256 * 16 / 1e9;
        {
            alignas(16) int32_t acc[16];
            const int64_t t0 = chibi_asr::now_us();
            for (int i = 0; i < CALLS; i++) chibi_asr::pie_gemv_s8_16(x_sram, b.stg, 256 / 16, acc);
            r.raw_pie_1c_gmacs = raw_gmac / ((chibi_asr::now_us() - t0) / 1e6);
        }
        chibi_asr::set_num_threads(2);
        {
            const int64_t t0 = chibi_asr::now_us();
            chibi_asr::parallel_pair(
                [&]() {
                    alignas(16) int32_t acc[16];
                    for (int i = 0; i < CALLS; i++) chibi_asr::pie_gemv_s8_16(x_sram, b.stg, 256 / 16, acc);
                },
                [&]() {
                    alignas(16) int32_t acc[16];
                    for (int i = 0; i < CALLS; i++) chibi_asr::pie_gemv_s8_16(x_sram, b.stg + 4096, 256 / 16, acc);
                });
            r.raw_pie_2c_gmacs = (2.0 * raw_gmac) / ((chibi_asr::now_us() - t0) / 1e6);
        }
    }

    chibi_asr::pie_set_enabled(false);
    chibi_asr::set_num_threads(1);
    r.c_1core_gmacs = timed(2);

    if (saved_pie) {
        chibi_asr::pie_set_enabled(true);
        chibi_asr::set_num_threads(1);
        r.pie_1core_gmacs = timed(ITERS);
        chibi_asr::set_num_threads(2);
        r.pie_2core_gmacs = timed(ITERS);
    }

    chibi_asr::pie_set_enabled(saved_pie);
    chibi_asr::set_num_threads(saved_thr);
    return r;
}

}  // namespace corep4x

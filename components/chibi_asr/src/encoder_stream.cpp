// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

// Incremental streaming encoder: one chunk at a time against a cache of the past frames (see encoder.h)

namespace chibi_asr {
namespace detail {

namespace {

void conformer_self_attention_stream(const Recognizer &rec, const std::string &pref,
                                     const float *x, float *out_add, int T_chunk,
                                     int pos0, EncoderLayerCache &lcache) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int heads = cfg.heads;
    const int dh = d / heads;
    const int max_left = cfg.stream_left * cfg.stream_chunk;  // 64

    AlignedBuf<int8_t> ln_q((size_t)T_chunk * d);
    AlignedBuf<float>  ln_s((size_t)T_chunk);
    layer_norm_quant_sym(x, T_chunk, d, rec.tensor(pref + ".norm.weight").f32(),
                         rec.tensor(pref + ".norm.bias").f32(), cfg.norm_eps,
                         ln_q.data(), ln_s.data());

    AlignedBuf<float> qkv((size_t)T_chunk * 3 * d);
    matmul_packed(ln_q.data(), ln_s.data(), nullptr, T_chunk,
                  rec.tensor(pref + ".qkv.weight"), rec.tensor(pref + ".qkv.bias").f32(),
                  qkv.data(), 3 * d, rec.staging(), rec.staging_bytes());

    const int hist_n = lcache.kv_len;
    const int total_kv = hist_n + T_chunk;
    AlignedBuf<float> ctx((size_t)T_chunk * d);

    // RoPE rows for positions pos0.. (same table values as the full encoder's)
    HalfRotaryTable rot(T_chunk, dh, cfg.rope_base, pos0);
    std::vector<int8_t> cur_qq((size_t)T_chunk * d), cur_kq((size_t)T_chunk * d), cur_vq((size_t)T_chunk * d);
    std::vector<float> cur_qs((size_t)T_chunk * heads), cur_ks((size_t)T_chunk * heads), cur_vs((size_t)T_chunk * heads);
    rope_quant_qkv(qkv.data(), T_chunk, d, heads, pos0, rot, cur_qq.data(), cur_qs.data(),
                   cur_kq.data(), cur_ks.data(), cur_vq.data(), cur_vs.data());

    // Window = cached past frames followed by this chunk, contiguous
    std::vector<int8_t> wk((size_t)total_kv * d), wv((size_t)total_kv * d);
    std::vector<float> wks((size_t)total_kv * heads), wvs((size_t)total_kv * heads);
    std::memcpy(wk.data(), lcache.k_q.data(), (size_t)hist_n * d);
    std::memcpy(wv.data(), lcache.v_q.data(), (size_t)hist_n * d);
    std::memcpy(wks.data(), lcache.k_s.data(), (size_t)hist_n * heads * sizeof(float));
    std::memcpy(wvs.data(), lcache.v_s.data(), (size_t)hist_n * heads * sizeof(float));
    std::memcpy(wk.data() + (size_t)hist_n * d, cur_kq.data(), (size_t)T_chunk * d);
    std::memcpy(wv.data() + (size_t)hist_n * d, cur_vq.data(), (size_t)T_chunk * d);
    std::memcpy(wks.data() + (size_t)hist_n * heads, cur_ks.data(), (size_t)T_chunk * heads * sizeof(float));
    std::memcpy(wvs.data() + (size_t)hist_n * heads, cur_vs.data(), (size_t)T_chunk * heads * sizeof(float));

    auto run = [&](int h0, int h1) {
        window_sdpa(cur_qq.data(), cur_qs.data(), T_chunk, wk.data(), wks.data(), wv.data(), wvs.data(), total_kv,
                    d, heads, h0, h1, ctx.data());
    };
    parallel_pair([&]() { run(0, heads / 2); }, [&]() { run(heads / 2, heads); });

    // Slide KV cache to keep at most max_left past frames
    if (max_left > 0) {
        int new_total = std::min(max_left, total_kv);
        int drop = total_kv - new_total;
        int keep_old = std::max(0, hist_n - drop);
        int take_new_start = std::max(0, drop - hist_n);
        int take_new = T_chunk - take_new_start;
        if (keep_old > 0 && drop > 0) {
            std::memmove(lcache.k_q.data(), lcache.k_q.data() + (size_t)drop * d, (size_t)keep_old * d);
            std::memmove(lcache.v_q.data(), lcache.v_q.data() + (size_t)drop * d, (size_t)keep_old * d);
            std::memmove(lcache.k_s.data(), lcache.k_s.data() + (size_t)drop * heads, (size_t)keep_old * heads * sizeof(float));
            std::memmove(lcache.v_s.data(), lcache.v_s.data() + (size_t)drop * heads, (size_t)keep_old * heads * sizeof(float));
        }
        if (take_new > 0) {
            std::memcpy(lcache.k_q.data() + (size_t)keep_old * d, cur_kq.data() + (size_t)take_new_start * d, (size_t)take_new * d);
            std::memcpy(lcache.v_q.data() + (size_t)keep_old * d, cur_vq.data() + (size_t)take_new_start * d, (size_t)take_new * d);
            std::memcpy(lcache.k_s.data() + (size_t)keep_old * heads, cur_ks.data() + (size_t)take_new_start * heads, (size_t)take_new * heads * sizeof(float));
            std::memcpy(lcache.v_s.data() + (size_t)keep_old * heads, cur_vs.data() + (size_t)take_new_start * heads, (size_t)take_new * heads * sizeof(float));
        }
        lcache.kv_len = keep_old + take_new;
    }

    linear_quant(ctx.data(), T_chunk, rec.tensor(pref + ".out.weight"), rec.tensor(pref + ".out.bias").f32(),
                 out_add, rec.staging(), rec.staging_bytes(), false, true, 1.0f);
}

}  // namespace

void EncoderStreamCache::init(const Config &cfg) {
    total_frames = 0;
    layers.resize(cfg.encoder_layers);
    const int pad = cfg.kernel - 1;
    const int max_kv = std::max(1, cfg.stream_left * cfg.stream_chunk);
    for (auto &lc : layers) {
        lc.conv_hist.assign((size_t)pad * cfg.d, 0.0f);
        lc.conv_len = 0;
        lc.k_q.assign((size_t)max_kv * cfg.d, 0);
        lc.k_s.assign((size_t)max_kv * cfg.heads, 0.0f);
        lc.v_q.assign((size_t)max_kv * cfg.d, 0);
        lc.v_s.assign((size_t)max_kv * cfg.heads, 0.0f);
        lc.kv_len = 0;
    }
}

void run_conformer_encoder_chunk(const Recognizer &rec, float *x_chunk, int T_chunk, EncoderStreamCache &cache) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int pos0 = cache.total_frames;

    for (int l = 0; l < cfg.encoder_layers; l++) {
        const std::string p = "blocks." + std::to_string(l);
        auto &lc = cache.layers[l];
        conformer_ff(rec, p + ".ff1", x_chunk, x_chunk, T_chunk, 0.5f);
        conformer_self_attention_stream(rec, p + ".attn", x_chunk, x_chunk, T_chunk, pos0, lc);
        conformer_conv(rec, p + ".conv", x_chunk, x_chunk, T_chunk, &lc.conv_hist, &lc.conv_len);
        conformer_ff(rec, p + ".ff2", x_chunk, x_chunk, T_chunk, 0.5f);
    }
    layer_norm(x_chunk, x_chunk, T_chunk, d, rec.tensor("norm.weight").f32(), rec.tensor("norm.bias").f32(), cfg.norm_eps);
    cache.total_frames += T_chunk;
}

}  // namespace detail
}  // namespace chibi_asr

// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace chibi_asr {
namespace detail {

void KVPool::init(int layers, int d, int heads) {
    L_ = layers;
    d_ = d;
    heads_ = heads;
    count_ = 0;
    node_bytes_ = ((size_t)2 * layers * d + (size_t)2 * layers * heads * sizeof(float) + 15) & ~size_t(15);
    blocks_.clear();
}

int KVPool::add() {
    if (count_ % BLOCK == 0) blocks_.emplace_back((size_t)BLOCK * node_bytes_);
    return count_++;
}

void DecoderCrossCache::build(const Recognizer &rec, const float *enc_out, int T) {
    const auto &cfg = rec.config();
    w.resize(cfg.decoder_layers);
    for (int l = 0; l < cfg.decoder_layers; l++) {
        const std::string p = "decoder.layers." + std::to_string(l) + ".";
        auto &W = w[l];
        W.norm1_w = &rec.tensor(p + "norm1.weight");
        W.norm1_b = &rec.tensor(p + "norm1.bias");
        W.qkv_w = &rec.tensor(p + "qkv.weight");
        W.qkv_b = &rec.tensor(p + "qkv.bias");
        W.self_q_norm_w = &rec.tensor(p + "self_q_norm.weight");
        W.self_q_norm_b = &rec.tensor(p + "self_q_norm.bias");
        W.self_k_norm_w = &rec.tensor(p + "self_k_norm.weight");
        W.self_k_norm_b = &rec.tensor(p + "self_k_norm.bias");
        W.self_out_w = &rec.tensor(p + "self_out.weight");
        W.self_out_b = &rec.tensor(p + "self_out.bias");
        W.norm2_w = &rec.tensor(p + "norm2.weight");
        W.norm2_b = &rec.tensor(p + "norm2.bias");
        W.q_w = &rec.tensor(p + "q.weight");
        W.q_b = &rec.tensor(p + "q.bias");
        W.cross_q_norm_w = &rec.tensor(p + "cross_q_norm.weight");
        W.cross_q_norm_b = &rec.tensor(p + "cross_q_norm.bias");
        W.cross_out_w = &rec.tensor(p + "cross_out.weight");
        W.cross_out_b = &rec.tensor(p + "cross_out.bias");
        W.ff_norm_w = &rec.tensor(p + "ff.norm.weight");
        W.ff_norm_b = &rec.tensor(p + "ff.norm.bias");
        W.ff_up_w = &rec.tensor(p + "ff.up.weight");
        W.ff_up_b = &rec.tensor(p + "ff.up.bias");
        W.ff_down_w = &rec.tensor(p + "ff.down.weight");
        W.ff_down_b = &rec.tensor(p + "ff.down.bias");
    }
    embed = &rec.tensor("decoder.embed.weight");
    norm_w = &rec.tensor("decoder.norm.weight");
    norm_b = &rec.tensor("decoder.norm.bias");
    T_enc = T;
    T_pad = align16(T);
    T_blocks = T_pad / 16;
    layers = cfg.decoder_layers;
    heads = cfg.heads;
    dh = cfg.d / heads;
    const int dh_chunks = dh / 16;

    const size_t k_head_stride = (size_t)T_blocks * dh * 16;
    const size_t v_head_stride = (size_t)dh_chunks * T_pad * 16;
    k_pack.reset((size_t)layers * heads * k_head_stride);
    k_s.reset((size_t)layers * heads * T_pad);
    v_pack.reset((size_t)layers * heads * v_head_stride);
    v_s.reset((size_t)layers * heads * T_pad);
    std::memset(k_pack.data(), 0, k_pack.size());
    std::memset(k_s.data(), 0, k_s.size() * sizeof(float));
    std::memset(v_pack.data(), 0, v_pack.size());
    std::memset(v_s.data(), 0, v_s.size() * sizeof(float));

    // Pre-quantize encoder output once for all 6 layers' kv projection!
    AlignedBuf<int8_t> mem_q((size_t)T * cfg.d);
    AlignedBuf<float>  mem_s((size_t)T);
    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            mem_s[t] = quantize_row_s8(enc_out + (size_t)t * cfg.d, cfg.d, cfg.d, mem_q.data() + (size_t)t * cfg.d);
        }
    });

    AlignedBuf<float> kv((size_t)T * 2 * cfg.d);
    for (int l = 0; l < layers; l++) {
        const std::string p = "decoder.layers." + std::to_string(l);
        matmul_packed(mem_q.data(), mem_s.data(), nullptr, T,
                      rec.tensor(p + ".kv.weight"), rec.tensor(p + ".kv.bias").f32(),
                      kv.data(), 2 * cfg.d, rec.staging(), rec.staging_bytes());

        const float *ck_w = rec.tensor(p + ".cross_k_norm.weight").f32();
        const float *ck_b = rec.tensor(p + ".cross_k_norm.bias").f32();

        auto pack_heads = [&](int h0, int h1) {
            alignas(16) float tmp_f[64];
            alignas(16) int8_t tmp_q[64];
            for (int h = h0; h < h1; h++) {
                const int off = h * dh;
                const size_t lh = (size_t)l * heads + h;
                int8_t *kp = k_pack.data() + lh * k_head_stride;
                float  *ks = k_s.data() + lh * T_pad;
                int8_t *vp = v_pack.data() + lh * v_head_stride;
                float  *vs = v_s.data() + lh * T_pad;

                for (int t = 0; t < T; t++) {
                    const float *kv_t = kv.data() + (size_t)t * 2 * cfg.d;
                    layer_norm_vec(kv_t + off, tmp_f, dh, ck_w, ck_b, cfg.norm_eps);
                    ks[t] = quantize_row_s8(tmp_f, dh, dh, tmp_q);
                    int kb = t >> 4, ko = t & 15;
                    int8_t *dst_k = kp + (size_t)kb * dh * 16 + ko;
                    for (int i = 0; i < dh; i++) dst_k[i * 16] = tmp_q[i];

                    vs[t] = quantize_row_s8(kv_t + cfg.d + off, dh, dh, tmp_q);
                    for (int db = 0; db < dh_chunks; db++) {
                        std::memcpy(vp + (size_t)db * T_pad * 16 + (size_t)t * 16, tmp_q + db * 16, 16);
                    }
                }
            }
        };
        int half_h = heads / 2;
        parallel_pair([&]() { pack_heads(0, half_h); },
                      [&]() { pack_heads(half_h, heads); });
    }
}

}  // namespace detail
}  // namespace chibi_asr

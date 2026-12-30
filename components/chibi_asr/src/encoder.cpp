// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace chibi_asr {
namespace detail {

// Scaled dot-product attention of nq queries over nk keys for heads [h0, h1). q/k/v are int8 [rows, d] with fp32
// scales [rows, heads]. The chunk-masked full encoder and the incremental streaming encoder both go through this
// one routine, so streaming chunk by chunk gives exactly the batch result.
void window_sdpa(const int8_t *q, const float *qs, int nq,
                 const int8_t *k, const float *ks, const int8_t *v, const float *vs, int nk,
                 int d, int heads, int h0, int h1, float *ctx) {
    const int dh = d / heads;
    const float inv_sqrt_d = 1.0f / std::sqrt((float)dh);
    const auto &elut = exp_neg_lut();
    AlignedBuf<float> scores((size_t)std::max(1, nk));
    for (int h = h0; h < h1; h++) {
        const int off = h * dh;
        for (int t = 0; t < nq; t++) {
            const int8_t *qq = q + (size_t)t * d + off;
            const float qsc = qs[(size_t)t * heads + h] * inv_sqrt_d;
            float max_sc = -1e30f;
            for (int j = 0; j < nk; j++) {
                const int8_t *kp = k + (size_t)j * d + off;
                int32_t dot = 0;
                for (int i = 0; i < dh; i += 4) {
                    dot += (int32_t)qq[i + 0] * kp[i + 0] + (int32_t)qq[i + 1] * kp[i + 1]
                         + (int32_t)qq[i + 2] * kp[i + 2] + (int32_t)qq[i + 3] * kp[i + 3];
                }
                float sc = (float)dot * (qsc * ks[(size_t)j * heads + h]);
                scores[j] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            float sum_e = 0.0f;
            for (int j = 0; j < nk; j++) {
                float e = elut(scores[j] - max_sc);
                scores[j] = e;
                sum_e += e;
            }
            const float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            float *dst = ctx + (size_t)t * d + off;
            std::memset(dst, 0, (size_t)dh * sizeof(float));
            for (int j = 0; j < nk; j++) {
                const int8_t *vp = v + (size_t)j * d + off;
                const float w = scores[j] * inv_s * vs[(size_t)j * heads + h];
                for (int i = 0; i < dh; i += 4) {
                    dst[i + 0] += w * (float)vp[i + 0];
                    dst[i + 1] += w * (float)vp[i + 1];
                    dst[i + 2] += w * (float)vp[i + 2];
                    dst[i + 3] += w * (float)vp[i + 3];
                }
            }
        }
    }
}

// RoPE on q and k of every head, then int8 per (row, head) for q, k and v: qkv [T, 3d] rows at positions pos0..
void rope_quant_qkv(float *qkv, int T, int d, int heads, int pos0, const HalfRotaryTable &rot,
                    int8_t *q_q, float *q_s, int8_t *k_q, float *k_s, int8_t *v_q, float *v_s) {
    const int dh = d / heads;
    const int half = rot.half;
    for (int t = 0; t < T; t++) {
        float *row = qkv + (size_t)t * 3 * d;
        const float *ct = rot.cos_tab.data() + (size_t)(pos0 + t - rot.start) * half;
        const float *st = rot.sin_tab.data() + (size_t)(pos0 + t - rot.start) * half;
        for (int h = 0; h < heads; h++) {
            const int off = h * dh;
            apply_half_rope(row + off, half, ct, st);
            apply_half_rope(row + d + off, half, ct, st);
            q_s[(size_t)t * heads + h] = quantize_row_s8(row + off, dh, dh, q_q + (size_t)t * d + off);
            k_s[(size_t)t * heads + h] = quantize_row_s8(row + d + off, dh, dh, k_q + (size_t)t * d + off);
            v_s[(size_t)t * heads + h] = quantize_row_s8(row + 2 * d + off, dh, dh, v_q + (size_t)t * d + off);
        }
    }
}

namespace {

// Chunk-masked self-attention over the whole sequence: chunk c sees chunks c-left..c (all past when left is 0).
void masked_attention(float *qkv, int T, int d, int heads, int chunk, int left, const HalfRotaryTable &rot,
                      float *ctx) {
    AlignedBuf<int8_t> q_q((size_t)T * d), k_q((size_t)T * d), v_q((size_t)T * d, T <= 80);
    AlignedBuf<float> q_s((size_t)T * heads), k_s((size_t)T * heads), v_s((size_t)T * heads);
    rope_quant_qkv(qkv, T, d, heads, 0, rot, q_q.data(), q_s.data(), k_q.data(), k_s.data(), v_q.data(), v_s.data());
    auto run = [&](int h0, int h1) {
        for (int c0 = 0; c0 < T; c0 += chunk) {
            const int nq = std::min(chunk, T - c0);
            const int lo = left > 0 ? std::max(0, c0 - left * chunk) : 0;
            const int hi = c0 + nq;
            window_sdpa(q_q.data() + (size_t)c0 * d, q_s.data() + (size_t)c0 * heads, nq,
                        k_q.data() + (size_t)lo * d, k_s.data() + (size_t)lo * heads,
                        v_q.data() + (size_t)lo * d, v_s.data() + (size_t)lo * heads, hi - lo,
                        d, heads, h0, h1, ctx + (size_t)c0 * d);
        }
    };
    parallel_pair([&]() { run(0, heads / 2); }, [&]() { run(heads / 2, heads); });
}

// Self-attention with Half-split RoPE, optional chunk/left mask, and PIE int8 SDPA
void conformer_self_attention(const Recognizer &rec, const std::string &pref,
                              const float *x, float *out_add, int T,
                              int chunk, int left, const HalfRotaryTable &rot) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int heads = cfg.heads;
    const int dh = d / heads;  // 64
    const int dh_chunks = dh / 16;  // 4
    const float inv_sqrt_d = 1.0f / std::sqrt((float)dh);
    const bool use_pie = pie_is_enabled();

    AlignedBuf<int8_t> ln_q((size_t)T * d, T <= 96);
    AlignedBuf<float>  ln_s((size_t)T);
    layer_norm_quant_sym(x, T, d, rec.tensor(pref + ".norm.weight").f32(),
                         rec.tensor(pref + ".norm.bias").f32(), cfg.norm_eps,
                         ln_q.data(), ln_s.data());

    AlignedBuf<float> qkv((size_t)T * 3 * d);
    matmul_packed(ln_q.data(), ln_s.data(), nullptr, T,
                  rec.tensor(pref + ".qkv.weight"), rec.tensor(pref + ".qkv.bias").f32(),
                  qkv.data(), 3 * d, rec.staging(), rec.staging_bytes());

    AlignedBuf<float> ctx((size_t)T * d);
    if (chunk > 0) {
        masked_attention(qkv.data(), T, d, heads, chunk, left, rot, ctx.data());
        linear_quant(ctx.data(), T, rec.tensor(pref + ".out.weight"), rec.tensor(pref + ".out.bias").f32(),
                     out_add, rec.staging(), rec.staging_bytes(), false, true, 1.0f);
        return;
    }
    const int T_pad = align16(T);
    const int T_blocks = T_pad / 16;

    // Pack & run SDPA per head (parallelized across heads: 2 heads per core)
    auto run_heads = [&](int h0, int h1) {
        const auto &elut = exp_neg_lut();
        const float *etab = elut.tab;
        const float *rc = rot.cos_tab.data();
        const float *rs = rot.sin_tab.data();
        const int half = rot.half;

        AlignedBuf<int8_t> q_q((size_t)T * dh, T <= 80);
        AlignedBuf<float>  q_s((size_t)T);
        AlignedBuf<int8_t> k_pack((size_t)T_blocks * dh * 16, T <= 80);
        AlignedBuf<float>  k_s((size_t)T_pad);
        AlignedBuf<int8_t> v_pack((size_t)dh_chunks * T_pad * 16);
        AlignedBuf<float>  v_s((size_t)T_pad);
        AlignedBuf<float>  scores((size_t)T_pad);
        AlignedBuf<int32_t> acc_k((size_t)4 * T_pad);
        AlignedBuf<int8_t>  p_q((size_t)4 * T_pad);
        alignas(16) int32_t acc_v[4 * 64];
        alignas(16) float tmp_f[64];
        alignas(16) int8_t tmp_q[64];

        for (int h = h0; h < h1; h++) {
            const int h_off = h * dh;
            std::memset(k_pack.data(), 0, k_pack.size());
            std::memset(k_s.data(), 0, k_s.size() * sizeof(float));
            std::memset(v_pack.data(), 0, v_pack.size());
            std::memset(v_s.data(), 0, v_s.size() * sizeof(float));

            // Quantize Q (with RoPE), K (with RoPE, 16-col packed), V (transposed 16-col packed)
            // Note: For masked attention, V is weighted by non-negative p_q (unsigned 0..127 -> symmetric s8 works directly!)
            for (int t = 0; t < T; t++) {
                const float *qkv_t = qkv.data() + (size_t)t * 3 * d;
                // Q
                std::memcpy(tmp_f, qkv_t + h_off, (size_t)dh * sizeof(float));
                apply_half_rope(tmp_f, half, rc + (size_t)t * half, rs + (size_t)t * half);
                q_s[t] = quantize_row_s8(tmp_f, dh, dh, q_q.data() + (size_t)t * dh);

                // K
                std::memcpy(tmp_f, qkv_t + d + h_off, (size_t)dh * sizeof(float));
                apply_half_rope(tmp_f, half, rc + (size_t)t * half, rs + (size_t)t * half);
                k_s[t] = quantize_row_s8(tmp_f, dh, dh, tmp_q);
                int kb = t >> 4, ko = t & 15;
                int8_t *dst_k = k_pack.data() + (size_t)kb * dh * 16 + ko;
                for (int i = 0; i < dh; i++) dst_k[i * 16] = tmp_q[i];

                // V
                std::memcpy(tmp_f, qkv_t + 2 * d + h_off, (size_t)dh * sizeof(float));
                v_s[t] = quantize_row_s8(tmp_f, dh, dh, tmp_q);
                for (int db = 0; db < dh_chunks; db++) {
                    std::memcpy(v_pack.data() + (size_t)db * T_pad * 16 + (size_t)t * 16, tmp_q + db * 16, 16);
                }
            }

            // Process queries in batches of 4
            for (int q0 = 0; q0 < T; q0 += 4) {
                const int q_cnt = std::min(4, T - q0);
                const int8_t *qq_b = q_q.data() + (size_t)q0 * dh;
                if (use_pie) pie_gemm_s8_16_blk_mf(qq_b, k_pack.data(), dh_chunks, T_blocks, q_cnt, acc_k.data());
                else gemm_s8_16_blk_mf_c(qq_b, k_pack.data(), dh_chunks, T_blocks, q_cnt, acc_k.data());

                float pw_s[4];
                for (int qi = 0; qi < q_cnt; qi++) {
                    const int t = q0 + qi;
                    const int k_lo = 0, k_hi = T;
                    const int32_t *ak = acc_k.data() + (size_t)qi * T_pad;
                    const float qs_sc = q_s[t] * inv_sqrt_d;
                    float max_sc = -1e30f;
                    for (int k = k_lo; k < k_hi; k++) {
                        float sc = (float)ak[k] * (qs_sc * k_s[k]);
                        scores[k] = sc;
                        if (sc > max_sc) max_sc = sc;
                    }
                    float sum_e = 0.0f, max_pw = 0.0f;
                    for (int k = k_lo; k < k_hi; k++) {
                        float dx = scores[k] - max_sc;
                        float e = (dx <= ExpNegLut::XMIN) ? 0.0f : etab[(int)((dx - ExpNegLut::XMIN) * ExpNegLut::INV_STEP + 0.5f)];
                        sum_e += e;
                        float pw = e * v_s[k];
                        scores[k] = pw;
                        if (pw > max_pw) max_pw = pw;
                    }
                    int8_t *pq = p_q.data() + (size_t)qi * T_pad;
                    std::memset(pq, 0, (size_t)T_pad);
                    if (max_pw <= 0.0f || sum_e <= 0.0f) {
                        pw_s[qi] = 0.0f;
                    } else {
                        // Use positive int8 [0..127] directly so masked entries stay exact 0 with no v_col_sum offset!
                        float inv_pw = 127.0f / max_pw;
                        for (int k = k_lo; k < k_hi; k++) {
                            int qv = (int)(scores[k] * inv_pw + 0.5f);
                            pq[k] = (int8_t)(qv > 127 ? 127 : qv);
                        }
                        pw_s[qi] = max_pw / (127.0f * sum_e);
                    }
                }

                if (use_pie) pie_gemm_s8_16_blk_mf(p_q.data(), v_pack.data(), T_blocks, dh_chunks, q_cnt, acc_v);
                else gemm_s8_16_blk_mf_c(p_q.data(), v_pack.data(), T_blocks, dh_chunks, q_cnt, acc_v);

                for (int qi = 0; qi < q_cnt; qi++) {
                    const float sc = pw_s[qi];
                    const int32_t *av = acc_v + (size_t)qi * dh;
                    float *dst = ctx.data() + (size_t)(q0 + qi) * d + h_off;
                    for (int i = 0; i < dh; i += 4) {
                        dst[i + 0] = (float)av[i + 0] * sc;
                        dst[i + 1] = (float)av[i + 1] * sc;
                        dst[i + 2] = (float)av[i + 2] * sc;
                        dst[i + 3] = (float)av[i + 3] * sc;
                    }
                }
            }
        }
    };

    int half_h = heads / 2;
    parallel_pair([&]() { run_heads(0, half_h); },
                  [&]() { run_heads(half_h, heads); });

    linear_quant(ctx.data(), T, rec.tensor(pref + ".out.weight"), rec.tensor(pref + ".out.bias").f32(),
                 out_add, rec.staging(), rec.staging_bytes(), false, true, 1.0f);
}

}  // namespace

void conformer_ff(const Recognizer &rec, const std::string &pref,
                  const float *x, float *out_add, int T, float scale_mul) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int ff = cfg.ff;

    AlignedBuf<int8_t> ln_q((size_t)T * d, T <= 96);
    AlignedBuf<float>  ln_s((size_t)T);
    layer_norm_quant_sym(x, T, d, rec.tensor(pref + ".norm.weight").f32(),
                         rec.tensor(pref + ".norm.bias").f32(), cfg.norm_eps,
                         ln_q.data(), ln_s.data());

    AlignedBuf<int8_t> h_q((size_t)T * ff);
    AlignedBuf<float>  h_s((size_t)T);
    AlignedBuf<float>  h_m((size_t)T);
    matmul_fused_act_quant(ln_q.data(), ln_s.data(), nullptr, T,
                           rec.tensor(pref + ".up.weight"), rec.tensor(pref + ".up.bias").f32(),
                           ACT_SILU, h_q.data(), h_s.data(), h_m.data(),
                           rec.staging(), rec.staging_bytes());

    matmul_packed(h_q.data(), h_s.data(), h_m.data(), T,
                  rec.tensor(pref + ".down.weight"), rec.tensor(pref + ".down.bias").f32(),
                  out_add, d, rec.staging(), rec.staging_bytes(), 0, -1, true, scale_mul);
}

void conformer_conv(const Recognizer &rec, const std::string &pref,
                    const float *x, float *out_add, int T,
                    std::vector<float> *hist, int *hist_len) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int K = cfg.kernel;  // 15
    const int pad = K - 1;     // 14

    AlignedBuf<int8_t> ln_q((size_t)T * d, T <= 96);
    AlignedBuf<float>  ln_s((size_t)T);
    layer_norm_quant_sym(x, T, d, rec.tensor(pref + ".norm.weight").f32(),
                         rec.tensor(pref + ".norm.bias").f32(), cfg.norm_eps,
                         ln_q.data(), ln_s.data());

    AlignedBuf<float> up_out((size_t)T * 2 * d);
    matmul_packed(ln_q.data(), ln_s.data(), nullptr, T,
                  rec.tensor(pref + ".up.weight"), rec.tensor(pref + ".up.bias").f32(),
                  up_out.data(), 2 * d, rec.staging(), rec.staging_bytes());

    // GLU(up_out): a * sigmoid(b) -> [T, d]
    AlignedBuf<float> glu((size_t)T * d);
    const auto &sig = sigmoid_lut();
    parallel_for_chunks(T, balanced_chunk(T, 32), [&](int t0, int t1) {
        for (int t = t0; t < t1; t++) {
            const float *u = up_out.data() + (size_t)t * 2 * d;
            float *g = glu.data() + (size_t)t * d;
            for (int c = 0; c < d; c++) {
                g[c] = u[c] * sig(u[d + c]);
            }
        }
    });

    // Causal Depthwise Conv1d (kernel=15, left-padded by 14 or streaming history)
    const float *dw_w = rec.tensor(pref + ".depthwise.weight").f32();  // [d, K]
    const float *dw_b = rec.tensor(pref + ".depthwise.bias").f32();    // [d]
    const float *ln2_w = rec.tensor(pref + ".norm2.weight").f32();
    const float *ln2_b = rec.tensor(pref + ".norm2.bias").f32();
    const auto &silu = silu_lut();

    // Transpose dw_w [d, K] -> w_kc [K, d] on stack/SRAM for vectorizable channel loop
    AlignedBuf<float> w_kc_buf((size_t)K * d, true);
    float *w_kc = w_kc_buf.data();
    for (int c = 0; c < d; c++) {
        for (int k = 0; k < K; k++) w_kc[k * d + c] = dw_w[c * K + k];
    }

    const int h_cnt = (hist && hist_len) ? *hist_len : 0;
    const float *h_ptr = (hist && h_cnt > 0) ? hist->data() : nullptr;

    AlignedBuf<int8_t> dw_q((size_t)T * d, T <= 96);
    AlignedBuf<float>  dw_s((size_t)T);
    AlignedBuf<float>  dw_m((size_t)T);

    parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
        alignas(16) float acc[256];
        alignas(16) float nrm[256];
        alignas(16) int8_t qs[256];
        for (int t = t0; t < t1; t++) {
            std::memcpy(acc, dw_b, (size_t)d * sizeof(float));
            for (int k = 0; k < K; k++) {
                int s = t - pad + k;
                const float *src = nullptr;
                if (s >= 0) {
                    src = glu.data() + (size_t)s * d;
                } else if (h_ptr && (s + h_cnt) >= 0) {
                    src = h_ptr + (size_t)(s + h_cnt) * d;
                } else {
                    continue;
                }
                const float *wp = w_kc + k * d;
                for (int c = 0; c < d; c += 4) {
                    acc[c + 0] += src[c + 0] * wp[c + 0];
                    acc[c + 1] += src[c + 1] * wp[c + 1];
                    acc[c + 2] += src[c + 2] * wp[c + 2];
                    acc[c + 3] += src[c + 3] * wp[c + 3];
                }
            }
            layer_norm_vec(acc, nrm, d, ln2_w, ln2_b, cfg.norm_eps);
            for (int c = 0; c < d; c++) nrm[c] = silu(nrm[c]);
            dw_s[t] = quantize_row_asym_s8(nrm, d, d, qs, &dw_m[t]);
            std::memcpy(dw_q.data() + (size_t)t * d, qs, (size_t)d);
        }
    });

    // Update streaming conv history (last `pad` frames of glu)
    if (hist && hist_len) {
        if (T >= pad) {
            std::memcpy(hist->data(), glu.data() + (size_t)(T - pad) * d, (size_t)pad * d * sizeof(float));
            *hist_len = pad;
        } else {
            int keep = std::min(h_cnt, pad - T);
            if (keep > 0) {
                std::memmove(hist->data(), hist->data() + (size_t)(h_cnt - keep) * d, (size_t)keep * d * sizeof(float));
            }
            std::memcpy(hist->data() + (size_t)keep * d, glu.data(), (size_t)T * d * sizeof(float));
            *hist_len = keep + T;
        }
    }

    matmul_packed(dw_q.data(), dw_s.data(), dw_m.data(), T,
                  rec.tensor(pref + ".down.weight"), rec.tensor(pref + ".down.bias").f32(),
                  out_add, d, rec.staging(), rec.staging_bytes(), 0, -1, true, 1.0f);
}

void run_conformer_encoder(const Recognizer &rec, float *x, int T, int chunk, int left) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int dh = d / cfg.heads;
    HalfRotaryTable rot(T, dh, cfg.rope_base);

    for (int l = 0; l < cfg.encoder_layers; l++) {
        rec.check_cancel();
        const std::string p = "blocks." + std::to_string(l);
        conformer_ff(rec, p + ".ff1", x, x, T, 0.5f);
        conformer_self_attention(rec, p + ".attn", x, x, T, chunk, left, rot);
        conformer_conv(rec, p + ".conv", x, x, T, nullptr, nullptr);
        conformer_ff(rec, p + ".ff2", x, x, T, 0.5f);
    }
    layer_norm(x, x, T, d, rec.tensor("norm.weight").f32(), rec.tensor("norm.bias").f32(), cfg.norm_eps);
}
}  // namespace detail
}  // namespace chibi_asr

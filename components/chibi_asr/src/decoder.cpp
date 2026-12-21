// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace chibi_asr {
namespace detail {

namespace {

constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

// One autoregressive decoder step for B rows at position `pos`: row b reads tokens[b], attends to the nodes
// chains[b][0..pos) and its own position, whose K and V it writes to out_nodes[b] -> logits[B, V]
void decoder_step(const Recognizer &rec, const DecoderCrossCache &cross, KVPool &pool,
                  const int *const *chains, const int *out_nodes, const HalfRotaryTable &rot,
                  const int *tokens, int B, int pos, float *logits_out) {
    const auto &cfg = rec.config();
    const int d = cfg.d;
    const int heads = cfg.heads;
    const int dh = d / heads;
    const int dh_chunks = dh / 16;
    const int half = dh / 2;
    const float inv_sqrt_d = 1.0f / std::sqrt((float)dh);
    const bool use_pie = pie_is_enabled();
    const auto &elut = exp_neg_lut();
    const float *etab = elut.tab;

    const auto &embed_w = *cross.embed;
    const int V = embed_w.rows;

    // 1. Token embedding lookup
    AlignedBuf<float> y((size_t)B * d);
    for (int b = 0; b < B; b++) {
        dequant_row_packed(embed_w, tokens[b], y.data() + (size_t)b * d);
    }

    AlignedBuf<int8_t> ln_q((size_t)B * d);
    AlignedBuf<float>  ln_s((size_t)B);
    AlignedBuf<float>  qkv((size_t)B * 3 * d);
    AlignedBuf<float>  q_cross((size_t)B * d);
    AlignedBuf<float>  ctx((size_t)B * d);
    AlignedBuf<int8_t> h_q((size_t)B * cfg.ff);
    AlignedBuf<float>  h_s((size_t)B);
    AlignedBuf<float>  h_m((size_t)B);

    // Buffers for cross-attention PIE SDPA
    const int T_enc = cross.T_enc;
    const int T_pad = cross.T_pad;
    const int T_blocks = cross.T_blocks;
    const size_t k_head_stride = (size_t)T_blocks * dh * 16;
    const size_t v_head_stride = (size_t)dh_chunks * T_pad * 16;

    AlignedBuf<int8_t>  cq_q((size_t)B * dh);
    AlignedBuf<float>   cq_s((size_t)B);
    AlignedBuf<int32_t> acc_k((size_t)B * T_pad);
    AlignedBuf<int8_t>  p_q((size_t)B * T_pad);
    AlignedBuf<int32_t> acc_v((size_t)B * dh);
    AlignedBuf<float>   scores((size_t)std::max(T_pad, pos + 1));

    const float *rc = rot.cos_tab.data() + (size_t)pos * half;
    const float *rs = rot.sin_tab.data() + (size_t)pos * half;

    for (int l = 0; l < cfg.decoder_layers; l++) {
        const DecoderLayerWeights &W = cross.w[l];

        // --- A. Causal Self-Attention with QK-Norm & RoPE ---
        layer_norm_quant_sym(y.data(), B, d, W.norm1_w->f32(),
                             W.norm1_b->f32(), cfg.norm_eps,
                             ln_q.data(), ln_s.data());
        matmul_packed(ln_q.data(), ln_s.data(), nullptr, B,
                      *W.qkv_w, W.qkv_b->f32(),
                      qkv.data(), 3 * d, rec.staging(), rec.staging_bytes());

        const float *sq_w = W.self_q_norm_w->f32();
        const float *sq_b = W.self_q_norm_b->f32();
        const float *sk_w = W.self_k_norm_w->f32();
        const float *sk_b = W.self_k_norm_b->f32();

        alignas(16) float q_nrm[64], k_nrm[64];
        alignas(16) int8_t qq[64];

        for (int b = 0; b < B; b++) {
            const float *qkv_b = qkv.data() + (size_t)b * 3 * d;
            int8_t *skq_cur = pool.kq(out_nodes[b], l);
            float  *sks_cur = pool.ks(out_nodes[b], l);
            int8_t *svq_cur = pool.vq(out_nodes[b], l);
            float  *svs_cur = pool.vs(out_nodes[b], l);
            auto node_at = [&](int k) { return k < pos ? chains[b][k] : out_nodes[b]; };

            for (int h = 0; h < heads; h++) {
                const int off = h * dh;
                // QK-Norm + RoPE
                layer_norm_vec(qkv_b + off, q_nrm, dh, sq_w, sq_b, cfg.norm_eps);
                layer_norm_vec(qkv_b + d + off, k_nrm, dh, sk_w, sk_b, cfg.norm_eps);
                apply_half_rope(q_nrm, half, rc, rs);
                apply_half_rope(k_nrm, half, rc, rs);

                // Store current K, V in Self-KV cache
                sks_cur[h] = quantize_row_s8(k_nrm, dh, dh, skq_cur + off);
                svs_cur[h] = quantize_row_s8(qkv_b + 2 * d + off, dh, dh, svq_cur + off);

                // Causal dot product over 0..pos
                float qs = quantize_row_s8(q_nrm, dh, dh, qq) * inv_sqrt_d;
                float max_sc = -1e30f;
                for (int k = 0; k <= pos; k++) {
                    const int8_t *kp = pool.kq(node_at(k), l) + off;
                    const float ks = pool.ks(node_at(k), l)[h];
                    int32_t dot = 0;
                    for (int i = 0; i < dh; i += 4) {
                        dot += (int32_t)qq[i + 0] * kp[i + 0] + (int32_t)qq[i + 1] * kp[i + 1]
                             + (int32_t)qq[i + 2] * kp[i + 2] + (int32_t)qq[i + 3] * kp[i + 3];
                    }
                    float sc = (float)dot * (qs * ks);
                    scores[k] = sc;
                    if (sc > max_sc) max_sc = sc;
                }
                float sum_e = 0.0f;
                for (int k = 0; k <= pos; k++) {
                    float e = elut(scores[k] - max_sc);
                    scores[k] = e;
                    sum_e += e;
                }
                float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                float *dst = ctx.data() + (size_t)b * d + off;
                std::memset(dst, 0, (size_t)dh * sizeof(float));
                for (int k = 0; k <= pos; k++) {
                    const int8_t *vp = pool.vq(node_at(k), l) + off;
                    const float vs = pool.vs(node_at(k), l)[h];
                    float w = scores[k] * inv_s * vs;
                    for (int i = 0; i < dh; i += 4) {
                        dst[i + 0] += w * (float)vp[i + 0];
                        dst[i + 1] += w * (float)vp[i + 1];
                        dst[i + 2] += w * (float)vp[i + 2];
                        dst[i + 3] += w * (float)vp[i + 3];
                    }
                }
            }
        }

        linear_quant(ctx.data(), B, *W.self_out_w, W.self_out_b->f32(),
                     y.data(), rec.staging(), rec.staging_bytes(), false, true, 1.0f);

        // --- B. Cross-Attention with QK-Norm (no RoPE) & PIE SDPA ---
        layer_norm_quant_sym(y.data(), B, d, W.norm2_w->f32(),
                             W.norm2_b->f32(), cfg.norm_eps,
                             ln_q.data(), ln_s.data());
        matmul_packed(ln_q.data(), ln_s.data(), nullptr, B,
                      *W.q_w, W.q_b->f32(),
                      q_cross.data(), d, rec.staging(), rec.staging_bytes());

        const float *cq_w = W.cross_q_norm_w->f32();
        const float *cq_b = W.cross_q_norm_b->f32();

        for (int h = 0; h < heads; h++) {
            const int off = h * dh;
            const size_t lh = (size_t)l * heads + h;
            const int8_t *kp = cross.k_pack.data() + lh * k_head_stride;
            const float  *ks = cross.k_s.data() + lh * T_pad;
            const int8_t *vp = cross.v_pack.data() + lh * v_head_stride;
            const float  *vs = cross.v_s.data() + lh * T_pad;

            for (int b = 0; b < B; b++) {
                layer_norm_vec(q_cross.data() + (size_t)b * d + off, q_nrm, dh, cq_w, cq_b, cfg.norm_eps);
                cq_s[b] = quantize_row_s8(q_nrm, dh, dh, cq_q.data() + (size_t)b * dh);
            }

            if (use_pie) pie_gemm_s8_16_blk_mf(cq_q.data(), kp, dh_chunks, T_blocks, B, acc_k.data());
            else gemm_s8_16_blk_mf_c(cq_q.data(), kp, dh_chunks, T_blocks, B, acc_k.data());

            std::vector<float> pw_s(B, 0.0f);
            for (int b = 0; b < B; b++) {
                const int32_t *ak = acc_k.data() + (size_t)b * T_pad;
                const float qs_sc = cq_s[b] * inv_sqrt_d;
                float max_sc = -1e30f;
                for (int k = 0; k < T_enc; k++) {
                    float sc = (float)ak[k] * (qs_sc * ks[k]);
                    scores[k] = sc;
                    if (sc > max_sc) max_sc = sc;
                }
                float sum_e = 0.0f, max_pw = 0.0f;
                for (int k = 0; k < T_enc; k++) {
                    float dx = scores[k] - max_sc;
                    float e = (dx <= ExpNegLut::XMIN) ? 0.0f : etab[(int)((dx - ExpNegLut::XMIN) * ExpNegLut::INV_STEP + 0.5f)];
                    sum_e += e;
                    float pw = e * vs[k];
                    scores[k] = pw;
                    if (pw > max_pw) max_pw = pw;
                }
                int8_t *pq = p_q.data() + (size_t)b * T_pad;
                std::memset(pq, 0, (size_t)T_pad);
                if (max_pw > 0.0f && sum_e > 0.0f) {
                    float inv_pw = 127.0f / max_pw;
                    for (int k = 0; k < T_enc; k++) {
                        int qv = (int)(scores[k] * inv_pw + 0.5f);
                        pq[k] = (int8_t)(qv > 127 ? 127 : qv);
                    }
                    pw_s[b] = max_pw / (127.0f * sum_e);
                }
            }

            if (use_pie) pie_gemm_s8_16_blk_mf(p_q.data(), vp, T_blocks, dh_chunks, B, acc_v.data());
            else gemm_s8_16_blk_mf_c(p_q.data(), vp, T_blocks, dh_chunks, B, acc_v.data());

            for (int b = 0; b < B; b++) {
                const float sc = pw_s[b];
                const int32_t *av = acc_v.data() + (size_t)b * dh;
                float *dst = ctx.data() + (size_t)b * d + off;
                for (int i = 0; i < dh; i += 4) {
                    dst[i + 0] = (float)av[i + 0] * sc;
                    dst[i + 1] = (float)av[i + 1] * sc;
                    dst[i + 2] = (float)av[i + 2] * sc;
                    dst[i + 3] = (float)av[i + 3] * sc;
                }
            }
        }

        linear_quant(ctx.data(), B, *W.cross_out_w, W.cross_out_b->f32(),
                     y.data(), rec.staging(), rec.staging_bytes(), false, true, 1.0f);

        // --- C. Feed-Forward (full 1.0x residual, SiLU) ---
        layer_norm_quant_sym(y.data(), B, d, W.ff_norm_w->f32(),
                             W.ff_norm_b->f32(), cfg.norm_eps,
                             ln_q.data(), ln_s.data());
        matmul_fused_act_quant(ln_q.data(), ln_s.data(), nullptr, B,
                               *W.ff_up_w, W.ff_up_b->f32(),
                               ACT_SILU, h_q.data(), h_s.data(), h_m.data(),
                               rec.staging(), rec.staging_bytes());
        matmul_packed(h_q.data(), h_s.data(), h_m.data(), B,
                      *W.ff_down_w, W.ff_down_b->f32(),
                      y.data(), d, rec.staging(), rec.staging_bytes(), 0, -1, true, 1.0f);
    }

    // Final norm + output projection (shared decoder.embed.weight, no bias)
    layer_norm_quant_sym(y.data(), B, d, cross.norm_w->f32(), cross.norm_b->f32(), cfg.norm_eps,
                         ln_q.data(), ln_s.data());
    matmul_packed(ln_q.data(), ln_s.data(), nullptr, B,
                  embed_w, nullptr, logits_out, V,
                  rec.staging(), rec.staging_bytes());
}

}  // namespace

std::vector<std::pair<std::vector<int>, float>>
run_decoder_beam(const Recognizer &rec, const DecoderCrossCache &cross, int T_enc, KVPool &pool,
                 const std::vector<std::vector<int>> &extra, std::vector<DecoderPartial> &partial) {
    const auto &cfg = rec.config();
    const int beam = cfg.beam;
    const int V = (int)cfg.text_tokens.size();
    const int limit = std::max(cfg.min_length, (int)((float)T_enc * cfg.length_ratio));
    const int dh = cfg.d / cfg.heads;

    HalfRotaryTable rot(limit + 1, dh, cfg.rope_base);
    partial.assign(extra.size(), DecoderPartial{});

    std::vector<std::vector<int>> hyps(beam);  // without leading BOS=0
    std::vector<std::vector<int>> chains(beam);  // node of each position before the current one
    std::vector<std::vector<int>> grown(beam);   // chains with the current position's node
    std::vector<int> out_nodes, row_toks;
    std::vector<const int *> chain_ptrs;
    std::vector<int> extra_row(extra.size(), -1);  // the step's row giving each sequence to rescore its position
    std::vector<int> cur_toks(beam, 0);
    std::vector<float> scores(beam, NEG_INF);
    scores[0] = 0.0f;
    int active_b = 1;

    std::vector<std::pair<std::vector<int>, float>> finished;
    AlignedBuf<float> logits((size_t)(beam + extra.size()) * V);
    AlignedBuf<float> lp((size_t)beam * V);

    struct TopItem { float sc; int src; int tok; };
    std::vector<TopItem> top_cand;
    top_cand.reserve((size_t)beam * 2 * beam);

    for (int step = 0; step < limit; step++) {
        rec.check_cancel();
        out_nodes.clear();
        row_toks.clear();
        chain_ptrs.clear();
        for (int b = 0; b < active_b; b++) {
            out_nodes.push_back(pool.add());
            row_toks.push_back(cur_toks[b]);
            chain_ptrs.push_back(chains[b].data());
        }
        // A sequence to rescore takes this position from the hypothesis that is its prefix or, once it has left the
        // beam, from a row of its own in the same step: the step's cost is reading the weights, not the rows.
        for (size_t c = 0; c < extra.size(); c++) {
            const auto &pc = partial[c];
            const auto &seq = extra[c];
            extra_row[c] = -1;
            if (pc.covered != step || step > (int)seq.size()) continue;
            for (int b = 0; b < active_b && extra_row[c] < 0; b++) {
                if (std::isfinite(scores[b]) && (int)hyps[b].size() == step &&
                    std::equal(hyps[b].begin(), hyps[b].end(), seq.begin()))
                    extra_row[c] = b;
            }
            if (extra_row[c] >= 0) continue;
            const int tok = step == 0 ? 0 : seq[step - 1];
            const int h = pc.chain.empty() ? -1 : pc.chain.back();  // a node fixes its whole history
            for (int r = active_b; r < (int)row_toks.size() && extra_row[c] < 0; r++) {
                const int *cr = chain_ptrs[r];
                if (row_toks[r] == tok && (step == 0 ? -1 : cr[step - 1]) == h) extra_row[c] = r;
            }
            if (extra_row[c] >= 0) continue;
            extra_row[c] = (int)row_toks.size();
            out_nodes.push_back(pool.add());
            row_toks.push_back(tok);
            chain_ptrs.push_back(pc.chain.data());
        }
        const int rows = (int)row_toks.size();
        decoder_step(rec, cross, pool, chain_ptrs.data(), out_nodes.data(), rot, row_toks.data(), rows, step,
                     logits.data());
        for (int b = 0; b < active_b; b++) {
            grown[b] = chains[b];
            grown[b].push_back(out_nodes[b]);
        }

        top_cand.clear();
        const int need = 2 * beam;
        for (int b = 0; b < active_b; b++) {
            if (!std::isfinite(scores[b])) continue;
            float *lp_b = lp.data() + (size_t)b * V;
            log_softmax_vec(logits.data() + (size_t)b * V, V, lp_b);
            // Keep top `need` tokens from this beam
            std::vector<int> idx(V);
            for (int v = 0; v < V; v++) idx[v] = v;
            std::partial_sort(idx.begin(), idx.begin() + need, idx.end(),
                              [&](int a, int c) { return lp_b[a] > lp_b[c]; });
            for (int j = 0; j < need; j++) {
                top_cand.push_back({scores[b] + lp_b[idx[j]], b, idx[j]});
            }
        }
        std::vector<float> row_lse(rows, 0.0f);
        for (int r = active_b; r < rows; r++) row_lse[r] = log_softmax_vec(logits.data() + (size_t)r * V, V, nullptr);
        for (size_t c = 0; c < extra.size(); c++) {
            const int r = extra_row[c];
            if (r < 0) continue;
            auto &pc = partial[c];
            const int tgt = step < (int)extra[c].size() ? extra[c][step] : 0;
            pc.sum += r < active_b ? lp[(size_t)r * V + tgt] : logits[(size_t)r * V + tgt] - row_lse[r];
            pc.covered = step + 1;
            if (r < active_b) {
                pc.chain = grown[r];
            } else {
                pc.chain.push_back(out_nodes[r]);
            }
        }
        std::sort(top_cand.begin(), top_cand.end(),
                  [](const TopItem &a, const TopItem &b) { return a.sc > b.sc; });
        if ((int)top_cand.size() > need) top_cand.resize(need);

        std::vector<std::vector<int>> next_hyps(beam);
        std::vector<std::vector<int>> next_chains(beam);
        std::vector<int> next_toks(beam, 0);
        std::vector<float> next_scores(beam, NEG_INF);
        int k = 0;

        for (const auto &it : top_cand) {
            if (!std::isfinite(it.sc)) break;
            if (it.tok == 0 || step + 1 >= limit) {
                std::vector<int> seq = hyps[it.src];
                if (it.tok != 0) seq.push_back(it.tok);
                finished.emplace_back(std::move(seq), it.sc);
                continue;
            }
            if (k < beam) {
                next_hyps[k] = hyps[it.src];
                next_hyps[k].push_back(it.tok);
                next_chains[k] = grown[it.src];
                next_toks[k] = it.tok;
                next_scores[k] = it.sc;
                k++;
            }
        }

        float best_done = NEG_INF;
        for (const auto &f : finished) {
            float norm_s = f.second / (float)(f.first.size() + 1);
            if (norm_s > best_done) best_done = norm_s;
        }
        if (k == 0 || ((int)finished.size() >= beam && next_scores[0] / (float)(step + 2) < best_done)) {
            break;
        }

        chains = std::move(next_chains);
        hyps = std::move(next_hyps);
        cur_toks = std::move(next_toks);
        scores = std::move(next_scores);
        active_b = k;
    }

    std::sort(finished.begin(), finished.end(), [](const auto &a, const auto &b) {
        return (a.second / (float)(a.first.size() + 1)) > (b.second / (float)(b.first.size() + 1));
    });
    if ((int)finished.size() > beam) finished.resize(beam);
    return finished;
}

std::vector<float>
run_decoder_scores(const Recognizer &rec, const DecoderCrossCache &cross, KVPool &pool,
                   const std::vector<std::vector<int>> &seqs, const std::vector<DecoderPartial> &partial) {
    const int K = (int)seqs.size();
    std::vector<float> out(K, 0.0f);
    if (K == 0) return out;

    const auto &cfg = rec.config();
    const int V = (int)cfg.text_tokens.size();
    const int dh = cfg.d / cfg.heads;
    int max_u = 1, start = 1 << 30;
    std::vector<std::vector<int>> chain(K);
    for (int c = 0; c < K; c++) {
        out[c] = partial[c].sum;
        chain[c] = partial[c].chain;
        max_u = std::max(max_u, (int)seqs[c].size() + 1);
        if (partial[c].covered <= (int)seqs[c].size()) start = std::min(start, partial[c].covered);
    }
    if (start >= max_u) return out;

    // Rows are the distinct (history, input token) pairs at each position. Rescoring each CTC candidate from the
    // start cost 2.4 s of a 5.9 s recognition of 3.6 s of audio on the CoreP4X (2026-12-21); they differ from the
    // beam hypotheses and from each other in a token or two.
    HalfRotaryTable rot(max_u + 1, dh, cfg.rope_base);
    AlignedBuf<float> logits((size_t)K * V);
    std::vector<int> row_of(K, -1), toks, hist, out_nodes;
    std::vector<const int *> chain_ptrs;
    std::vector<float> lse;
    for (int pos = start; pos < max_u; pos++) {
        rec.check_cancel();
        toks.clear();
        hist.clear();
        chain_ptrs.clear();
        for (int c = 0; c < K; c++) {
            const auto &s = seqs[c];
            row_of[c] = -1;
            if (partial[c].covered > pos || pos > (int)s.size()) continue;
            const int tok = pos == 0 ? 0 : s[pos - 1];
            const int h = chain[c].empty() ? -1 : chain[c].back();  // a node fixes its whole history
            int r = 0;
            while (r < (int)toks.size() && !(toks[r] == tok && hist[r] == h)) r++;
            if (r == (int)toks.size()) {
                toks.push_back(tok);
                hist.push_back(h);
                chain_ptrs.push_back(chain[c].data());
            }
            row_of[c] = r;
        }
        const int B = (int)toks.size();
        if (B == 0) continue;
        out_nodes.resize(B);
        for (int r = 0; r < B; r++) out_nodes[r] = pool.add();
        decoder_step(rec, cross, pool, chain_ptrs.data(), out_nodes.data(), rot, toks.data(), B, pos, logits.data());
        lse.assign(B, 0.0f);
        for (int r = 0; r < B; r++) lse[r] = log_softmax_vec(logits.data() + (size_t)r * V, V, nullptr);
        for (int c = 0; c < K; c++) {
            const int r = row_of[c];
            if (r < 0) continue;
            const auto &s = seqs[c];
            const int tgt = pos < (int)s.size() ? s[pos] : 0;
            out[c] += logits[(size_t)r * V + tgt] - lse[r];
            chain[c].push_back(out_nodes[r]);
        }
    }
    return out;
}

}  // namespace detail
}  // namespace chibi_asr

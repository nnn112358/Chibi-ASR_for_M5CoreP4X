// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "ctc.h"
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

namespace chibi_asr {
namespace detail {

namespace {

constexpr float NEG_INF = -std::numeric_limits<float>::infinity();

inline float logaddexp_f(float a, float b) {
    if (a == NEG_INF) return b;
    if (b == NEG_INF) return a;
    float hi = a > b ? a : b;
    float diff = std::fabs(a - b);
    if (diff > 30.0f) return hi;
    return hi + fast_logf(1.0f + fast_expf(-diff));
}

struct VecHash {
    size_t operator()(const std::vector<int> &v) const noexcept {
        size_t h = (size_t)14695981039346656037ull;
        for (int x : v) {
            h ^= (size_t)(uint32_t)x;
            h *= 1099511628211ull;
        }
        return h;
    }
};

struct BeamProb {
    float pb = NEG_INF;
    float pnb = NEG_INF;
    float total() const { return logaddexp_f(pb, pnb); }
};

}  // namespace

void CtcGreedyState::push_frame(const float *logits, int V) {
    int best = 0;
    float bv = logits[0];
    for (int i = 1; i < V; i++) {
        if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    if (best != 0 && best != prev_tok) {
        tokens.push_back(best);
    }
    prev_tok = best;
}

std::vector<int> run_kana_ctc_greedy(const Recognizer &rec, const float *enc_out, int T) {
    const auto &hw = rec.tensor("head.weight");
    const float *hb = rec.tensor("head.bias").f32();
    const int V = hw.rows;
    AlignedBuf<float> logits((size_t)T * V);
    linear_f32(enc_out, T, hw, hb, logits.data(), rec.staging(), rec.staging_bytes());
    CtcGreedyState st;
    for (int t = 0; t < T; t++) {
        st.push_frame(logits.data() + (size_t)t * V, V);
    }
    return st.tokens;
}

DisplayCtcOutput run_display_ctc_chunked(const Recognizer &rec, const float *enc_out, int T, bool do_prefix_beam) {
    const auto &cfg = rec.config();
    const auto &tw = rec.tensor("text_head.weight");
    const float *tb = rec.tensor("text_head.bias").f32();
    const int V = tw.rows;
    const int d = cfg.d;
    const int beam_k = cfg.ctc_beam;
    const int top_k = std::min(cfg.ctc_top, V - 1);
    const float skip_lp = fast_logf(cfg.blank_skip);

    DisplayCtcOutput out;
    out.lse.resize(T);
    out.blank_lp.resize(T);

    CtcGreedyState greedy;
    std::unordered_map<std::vector<int>, BeamProb, VecHash> beams;
    if (do_prefix_beam) {
        beams[{}] = BeamProb{0.0f, NEG_INF};
    }

    constexpr int CHUNK_T = 16;
    AlignedBuf<int8_t> x_q((size_t)CHUNK_T * d);
    AlignedBuf<float>  x_s((size_t)CHUNK_T);
    AlignedBuf<float>  logits((size_t)CHUNK_T * V);
    AlignedBuf<float>  row_lp((size_t)V);
    std::vector<int> top_idx(V);

    for (int t0 = 0; t0 < T; t0 += CHUNK_T) {
        const int tc = std::min(CHUNK_T, T - t0);
        for (int ti = 0; ti < tc; ti++) {
            x_s[ti] = quantize_row_s8(enc_out + (size_t)(t0 + ti) * d, d, d, x_q.data() + (size_t)ti * d);
        }
        matmul_packed(x_q.data(), x_s.data(), nullptr, tc, tw, tb, logits.data(), V,
                      rec.staging(), rec.staging_bytes());

        for (int ti = 0; ti < tc; ti++) {
            const int t = t0 + ti;
            const float *lg = logits.data() + (size_t)ti * V;
            greedy.push_frame(lg, V);

            float lse = log_softmax_vec(lg, V, do_prefix_beam ? row_lp.data() : nullptr);
            out.lse[t] = lse;
            out.blank_lp[t] = lg[0] - lse;

            if (!do_prefix_beam) continue;

            if (row_lp[0] > skip_lp) {
                for (auto &kv : beams) {
                    kv.second.pb = kv.second.total() + row_lp[0];
                    kv.second.pnb = NEG_INF;
                }
                continue;
            }

            // Pick top_k tokens + blank (0)
            std::iota(top_idx.begin(), top_idx.end(), 0);
            std::nth_element(top_idx.begin(), top_idx.begin() + top_k, top_idx.end(),
                             [&](int a, int b) { return row_lp[a] > row_lp[b]; });
            std::vector<int> cand;
            cand.reserve(top_k + 1);
            bool has_zero = false;
            for (int i = 0; i < top_k; i++) {
                cand.push_back(top_idx[i]);
                if (top_idx[i] == 0) has_zero = true;
            }
            if (!has_zero) cand.push_back(0);

            std::unordered_map<std::vector<int>, BeamProb, VecHash> nxt;
            nxt.reserve(beams.size() * cand.size());
            for (const auto &kv : beams) {
                const auto &prefix = kv.first;
                const float pb = kv.second.pb;
                const float pnb = kv.second.pnb;
                const float total = logaddexp_f(pb, pnb);
                for (int c : cand) {
                    const float p = row_lp[c];
                    if (c == 0) {
                        auto &e = nxt[prefix];
                        e.pb = logaddexp_f(e.pb, total + p);
                        continue;
                    }
                    std::vector<int> ext = prefix;
                    ext.push_back(c);
                    if (!prefix.empty() && prefix.back() == c) {
                        auto &e_ext = nxt[ext];
                        e_ext.pnb = logaddexp_f(e_ext.pnb, pb + p);
                        auto &e_pre = nxt[prefix];
                        e_pre.pnb = logaddexp_f(e_pre.pnb, pnb + p);
                    } else {
                        auto &e_ext = nxt[ext];
                        e_ext.pnb = logaddexp_f(e_ext.pnb, total + p);
                    }
                }
            }

            // Prune to top `beam_k`
            std::vector<std::pair<std::vector<int>, BeamProb>> ranked(nxt.begin(), nxt.end());
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto &a, const auto &b) { return a.second.total() > b.second.total(); });
            if ((int)ranked.size() > beam_k) ranked.resize(beam_k);
            beams.clear();
            for (auto &kv : ranked) beams.emplace(std::move(kv.first), kv.second);
        }
    }

    out.greedy_tokens = std::move(greedy.tokens);
    if (do_prefix_beam) {
        out.prefix_beams.reserve(beams.size());
        for (const auto &kv : beams) {
            out.prefix_beams.emplace_back(kv.first, kv.second.total());
        }
        std::sort(out.prefix_beams.begin(), out.prefix_beams.end(),
                  [](const auto &a, const auto &b) { return a.second > b.second; });
    }
    return out;
}

std::vector<float> compute_ctc_scores(const Recognizer &rec, const float *enc_out, int T,
                                      const std::vector<float> &lse, const std::vector<float> &blank_lp,
                                      const std::vector<std::vector<int>> &candidates) {
    const auto &cfg = rec.config();
    const auto &tw = rec.tensor("text_head.weight");
    const float *tb = rec.tensor("text_head.bias").f32();
    const int d = cfg.d;
    const float unaligned = cfg.unaligned_ctc;

    // Collect unique non-blank token IDs across all candidates
    std::unordered_map<int, int> tok_to_idx;
    std::vector<int> unique_toks;
    for (const auto &seq : candidates) {
        for (int tok : seq) {
            if (tok != 0 && tok_to_idx.find(tok) == tok_to_idx.end()) {
                tok_to_idx[tok] = (int)unique_toks.size();
                unique_toks.push_back(tok);
            }
        }
    }

    const int U = (int)unique_toks.size();
    // Dequantize only the U needed rows of text_head and compute sparse log_probs [T, U]
    AlignedBuf<float> sub_w((size_t)std::max(1, U) * d);
    std::vector<float> sub_b(U);
    for (int u = 0; u < U; u++) {
        int id = unique_toks[u];
        dequant_row_packed(tw, id, sub_w.data() + (size_t)u * d);
        sub_b[u] = tb[id];
    }

    AlignedBuf<float> sparse_lp((size_t)T * std::max(1, U));
    if (U > 0) {
        parallel_for_chunks(T, balanced_chunk(T, 16), [&](int t0, int t1) {
            for (int t = t0; t < t1; t++) {
                const float *xp = enc_out + (size_t)t * d;
                const float lse_t = lse[t];
                float *dst = sparse_lp.data() + (size_t)t * U;
                for (int u = 0; u < U; u++) {
                    const float *wp = sub_w.data() + (size_t)u * d;
                    float s0 = sub_b[u], s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                    for (int k = 0; k < d; k += 4) {
                        s0 += xp[k + 0] * wp[k + 0];
                        s1 += xp[k + 1] * wp[k + 1];
                        s2 += xp[k + 2] * wp[k + 2];
                        s3 += xp[k + 3] * wp[k + 3];
                    }
                    dst[u] = (s0 + s1 + s2 + s3) - lse_t;
                }
            }
        });
    }

    // Standard log-space CTC forward DP per candidate
    std::vector<float> scores(candidates.size(), unaligned);
    for (size_t ci = 0; ci < candidates.size(); ci++) {
        const auto &seq = candidates[ci];
        const int L = (int)seq.size();
        if (L == 0) {
            float s = 0.0f;
            for (int t = 0; t < T; t++) s += blank_lp[t];
            scores[ci] = s;
            continue;
        }
        int repeats = 0;
        for (int i = 1; i < L; i++) if (seq[i] == seq[i - 1]) repeats++;
        if (T < L + repeats) {
            scores[ci] = unaligned;
            continue;
        }

        const int S = 2 * L + 1;
        std::vector<int> ext_u(S, -1);  // -1 = blank, else index into unique_toks
        for (int i = 0; i < L; i++) ext_u[2 * i + 1] = tok_to_idx[seq[i]];

        std::vector<float> prev(S, NEG_INF), cur(S, NEG_INF);
        prev[0] = blank_lp[0];
        prev[1] = sparse_lp[ext_u[1]];

        for (int t = 1; t < T; t++) {
            const float blp = blank_lp[t];
            const float *slp = sparse_lp.data() + (size_t)t * U;
            cur[0] = prev[0] + blp;
            for (int s = 1; s < S; s++) {
                float acc = logaddexp_f(prev[s], prev[s - 1]);
                if (s >= 2 && ext_u[s] >= 0 && ext_u[s] != ext_u[s - 2]) {
                    acc = logaddexp_f(acc, prev[s - 2]);
                }
                cur[s] = acc + (ext_u[s] < 0 ? blp : slp[ext_u[s]]);
            }
            std::swap(prev, cur);
        }
        float sc = logaddexp_f(prev[S - 1], prev[S - 2]);
        scores[ci] = std::isfinite(sc) ? sc : unaligned;
    }
    return scores;
}

}  // namespace detail
}  // namespace chibi_asr

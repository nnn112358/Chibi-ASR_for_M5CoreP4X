// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"
#include "ctc.h"
#include "decoder.h"
#include "encoder.h"
#include "fbank.h"
#include "nn_ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace chibi_asr {

using namespace detail;

namespace {

std::vector<std::string> split_tab(const std::string &line) {
    std::vector<std::string> out;
    size_t start = 0;
    while (true) {
        size_t pos = line.find('\t', start);
        if (pos == std::string::npos) {
            out.push_back(line.substr(start));
            break;
        }
        out.push_back(line.substr(start, pos - start));
        start = pos + 1;
    }
    return out;
}

}  // namespace

Recognizer::Recognizer(ModelBuffer &&model_buf, size_t staging_bytes, bool low_memory)
    : buf_(std::move(model_buf)), full_staging_bytes_(staging_bytes), low_mem_(low_memory) {
    chibi_asr::set_low_memory(low_memory);
    parse_model();
    init_fbank_tables();
    if (!low_mem_ && full_staging_bytes_ > 0) {
        staging_ = static_cast<int8_t *>(alloc_internal_only(full_staging_bytes_));
        staging_bytes_ = staging_ ? full_staging_bytes_ : 0;
    }
}

Recognizer::~Recognizer() {
    if (staging_) free_aligned(staging_);
}

void Recognizer::set_low_memory(bool en) {
    low_mem_ = en;
    chibi_asr::set_low_memory(en);
    if (en) {
        if (staging_) { free_aligned(staging_); staging_ = nullptr; }
        staging_bytes_ = 0;
    } else if (!staging_ && full_staging_bytes_ > 0) {
        staging_ = static_cast<int8_t *>(alloc_internal_only(full_staging_bytes_));
        staging_bytes_ = staging_ ? full_staging_bytes_ : 0;
    }
}

void Recognizer::parse_config(const char *data, size_t len) {
    std::istringstream iss(std::string(data, len));
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto cols = split_tab(line);
        if (cols.size() < 2) continue;
        const std::string &k = cols[0];
        if (k == "name") cfg_.name = cols[1];
        else if (k == "version") cfg_.version = cols[1];
        else if (k == "sample_rate") cfg_.sample_rate = std::stoi(cols[1]);
        else if (k == "n_fft") cfg_.n_fft = std::stoi(cols[1]);
        else if (k == "hop") cfg_.hop = std::stoi(cols[1]);
        else if (k == "window") cfg_.window = std::stoi(cols[1]);
        else if (k == "n_mels") cfg_.n_mels = std::stoi(cols[1]);
        else if (k == "f_min") cfg_.f_min = std::stof(cols[1]);
        else if (k == "f_max") cfg_.f_max = std::stof(cols[1]);
        else if (k == "log_floor") cfg_.log_floor = std::stof(cols[1]);
        else if (k == "d") cfg_.d = std::stoi(cols[1]);
        else if (k == "heads") cfg_.heads = std::stoi(cols[1]);
        else if (k == "ff") cfg_.ff = std::stoi(cols[1]);
        else if (k == "kernel") cfg_.kernel = std::stoi(cols[1]);
        else if (k == "subsample_channels") cfg_.subsample_channels = std::stoi(cols[1]);
        else if (k == "encoder_layers") cfg_.encoder_layers = std::stoi(cols[1]);
        else if (k == "decoder_layers") cfg_.decoder_layers = std::stoi(cols[1]);
        else if (k == "rope_base") cfg_.rope_base = std::stof(cols[1]);
        else if (k == "norm_eps") cfg_.norm_eps = std::stof(cols[1]);
        else if (k == "stream_chunk") cfg_.stream_chunk = std::stoi(cols[1]);
        else if (k == "stream_left") cfg_.stream_left = std::stoi(cols[1]);
        else if (k == "pad") cfg_.pad = std::stof(cols[1]);
        else if (k == "beam") cfg_.beam = std::stoi(cols[1]);
        else if (k == "length_ratio") cfg_.length_ratio = std::stof(cols[1]);
        else if (k == "min_length") cfg_.min_length = std::stoi(cols[1]);
        else if (k == "ctc_beam") cfg_.ctc_beam = std::stoi(cols[1]);
        else if (k == "ctc_top") cfg_.ctc_top = std::stoi(cols[1]);
        else if (k == "blank_skip") cfg_.blank_skip = std::stof(cols[1]);
        else if (k == "w_ctc") cfg_.w_ctc = std::stof(cols[1]);
        else if (k == "b_len") cfg_.b_len = std::stof(cols[1]);
        else if (k == "unaligned_ctc") cfg_.unaligned_ctc = std::stof(cols[1]);
        else if (k == "unknown") cfg_.unknown = cols[1];
        else if (k == "kana_tokens") cfg_.kana_tokens.assign(cols.begin() + 1, cols.end());
        else if (k == "text_tokens") cfg_.text_tokens.assign(cols.begin() + 1, cols.end());
    }
    cfg_.text_shown.clear();
    cfg_.text_shown.reserve(cfg_.text_tokens.size());
    for (size_t i = 0; i < cfg_.text_tokens.size(); i++) {
        if (i == 0) cfg_.text_shown.push_back("");
        else if (i == 1) cfg_.text_shown.push_back(cfg_.unknown);
        else cfg_.text_shown.push_back(cfg_.text_tokens[i]);
    }
}

void Recognizer::parse_model() {
    if (!buf_.data || buf_.size < sizeof(InnerHeader))
        throw std::runtime_error("model buffer too small");
    const auto *hdr = reinterpret_cast<const InnerHeader *>(buf_.data);
    if (hdr->magic != INNER_MAGIC || hdr->version != FORMAT_VERSION)
        throw std::runtime_error("invalid CHAS inner header");
    if (hdr->total_size > buf_.size)
        throw std::runtime_error("CHAS total_size exceeds buffer");

    parse_config(reinterpret_cast<const char *>(buf_.data + hdr->config_offset), hdr->config_size);

    const auto *toc = reinterpret_cast<const TensorRecord *>(buf_.data + hdr->toc_offset);
    size_t total_row_sums = 0;
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        if (toc[i].dtype == DTYPE_Q8_PACKED || toc[i].dtype == DTYPE_Q4_PACKED) {
            total_row_sums += toc[i].rows_pad;
        }
    }
    row_sums_storage_.assign(total_row_sums, 0.0f);
    size_t rs_off = 0;
    std::vector<float> tmp_row;

    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        const auto &r = toc[i];
        TensorView tv;
        tv.dtype = r.dtype;
        tv.rows = (int)r.rows;
        tv.cols = (int)r.cols;
        tv.rows_pad = (int)r.rows_pad;
        tv.cols_pad = (int)r.cols_pad;
        tv.group_size = (int)r.reserved;
        tv.data = buf_.data + r.data_offset;
        tv.scale = r.scale_offset ? reinterpret_cast<const float *>(buf_.data + r.scale_offset) : nullptr;

        if (r.dtype == DTYPE_Q8_PACKED || r.dtype == DTYPE_Q4_PACKED) {
            float *rs = row_sums_storage_.data() + rs_off;
            rs_off += r.rows_pad;
            // Only needed for tensors that take asymmetric inputs (ff.down, conv.down) - fast to compute for all!
            const std::string tname(r.name);
            if (tname.find(".down.weight") != std::string::npos) {
                tmp_row.resize(tv.cols);
                for (int row = 0; row < tv.rows; row++) {
                    dequant_row_packed(tv, row, tmp_row.data());
                    float s = 0.0f;
                    for (int k = 0; k < tv.cols; k++) s += tmp_row[k];
                    rs[row] = s;
                }
            }
            tv.row_sum = rs;
        }

        tensors_.emplace(std::string(r.name), tv);
    }
}

void Recognizer::init_fbank_tables() {
    build_hann_window(cfg_.window, hann_win_);
    build_mel_filters(cfg_, mel_fb_);
}

const TensorView &Recognizer::tensor(const std::string &name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor: " + name);
    return it->second;
}

bool Recognizer::has_tensor(const std::string &name) const {
    return tensors_.find(name) != tensors_.end();
}

int Recognizer::encoder_frames(int n_samples) const {
    if (n_samples < cfg_.window) return 0;
    int m = (n_samples - cfg_.window) / cfg_.hop + 1;
    int t1 = (m >= 3) ? ((m - 3) / 2 + 1) : 0;
    return (t1 >= 3) ? ((t1 - 3) / 2 + 1) : 0;
}

std::string Recognizer::decode_kana(const std::vector<int> &tokens) const {
    std::string out;
    for (int c : tokens) {
        if (c >= 0 && c < (int)cfg_.kana_tokens.size()) out += cfg_.kana_tokens[c];
    }
    return out;
}

std::string Recognizer::decode_text(const std::vector<int> &tokens) const {
    std::string out;
    for (int c : tokens) {
        if (c >= 0 && c < (int)cfg_.text_shown.size()) out += cfg_.text_shown[c];
    }
    return out;
}

std::vector<float> Recognizer::debug_log_mel(const float *samples, int n_samples, int *out_T) const {
    int T_mel = (n_samples >= cfg_.window) ? ((n_samples - cfg_.window) / cfg_.hop + 1) : 0;
    if (out_T) *out_T = T_mel;
    if (T_mel <= 0) return {};
    std::vector<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(samples, n_samples, cfg_, hann_win_.data(), mel_fb_.data(),
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    return mel;
}

std::vector<float> Recognizer::debug_encode(const float *samples, int n_samples, int *out_T, int chunk, int left) {
    int T_enc = encoder_frames(n_samples);
    if (out_T) *out_T = T_enc;
    if (T_enc <= 0) return {};
    int T_mel = (n_samples - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(samples, n_samples, cfg_, hann_win_.data(), mel_fb_.data(),
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    std::vector<float> x((size_t)T_enc * cfg_.d);
    run_subsample_tiled(*this, mel.data(), T_mel, x.data());
    run_conformer_encoder(*this, x.data(), T_enc, chunk, left);
    return x;
}

Result Recognizer::recognize_i16(const int16_t *pcm, int n_samples, Timings *timings, const RecognizeOptions &opt) {
    AlignedBuf<float> f((size_t)std::max(1, n_samples));
    constexpr float INV_32768 = 1.0f / 32768.0f;
    for (int i = 0; i < n_samples; i++) f[i] = (float)pcm[i] * INV_32768;
    return recognize(f.data(), n_samples, timings, opt);
}

Result Recognizer::recognize(const float *samples, int n_samples, Timings *timings, const RecognizeOptions &opt) {
    struct CancelScope {
        const std::atomic<bool> *&slot;
        ~CancelScope() { slot = nullptr; }
    } cancel_scope{keep_going_};
    keep_going_ = opt.keep_going;
    Result res;
    Timings local_t;
    Timings &tm = timings ? *timings : local_t;
    tm = Timings{};

    // Silence on both sides, as infer.py:recognize adds it; streaming adds it too (see stream_create)
    const int pad_n = (int)std::lround(cfg_.pad * cfg_.sample_rate);
    const int total_n = n_samples + 2 * pad_n;
    const int T_enc = encoder_frames(total_n);
    if (T_enc <= 0) return res;
    res.frames = T_enc;

    // 1. Log-Mel
    int64_t t0 = now_us();
    const int T_mel = (total_n - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel((size_t)T_mel * cfg_.n_mels);
    {
        AlignedBuf<float> padded((size_t)total_n);
        if (pad_n > 0) std::memset(padded.data(), 0, (size_t)pad_n * sizeof(float));
        if (n_samples > 0) std::memcpy(padded.data() + pad_n, samples, (size_t)n_samples * sizeof(float));
        if (pad_n > 0) std::memset(padded.data() + pad_n + n_samples, 0, (size_t)pad_n * sizeof(float));
        compute_log_mel(padded.data(), total_n, cfg_, hann_win_.data(), mel_fb_.data(),
                        tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    }
    int64_t t1 = now_us();
    tm.fbank_ms = (t1 - t0) / 1000.0;

    // 2. Subsample (tiled)
    AlignedBuf<float> enc_out((size_t)T_enc * cfg_.d);
    run_subsample_tiled(*this, mel.data(), T_mel, enc_out.data());
    mel.reset(0);  // free mel immediately
    int64_t t2 = now_us();
    tm.subsample_ms = (t2 - t1) / 1000.0;

    // 3. Conformer Encoder (12 blocks)
    int chunk = opt.streaming_enc ? cfg_.stream_chunk : 0;
    int left = opt.streaming_enc ? cfg_.stream_left : 0;
    run_conformer_encoder(*this, enc_out.data(), T_enc, chunk, left);
    int64_t t3 = now_us();
    tm.encoder_ms = (t3 - t2) / 1000.0;

    // 4. Kana CTC + Display CTC (chunked)
    auto kana_toks = run_kana_ctc_greedy(*this, enc_out.data(), T_enc);
    res.kana = decode_kana(kana_toks);

    auto disp_ctc = run_display_ctc_chunked(*this, enc_out.data(), T_enc, !opt.ctc_only);
    res.ctc = decode_text(disp_ctc.greedy_tokens);
    int64_t t4 = now_us();
    tm.ctc_ms = (t4 - t3) / 1000.0;

    if (opt.ctc_only) {
        res.text = res.ctc;
        return res;
    }

    // 5. Attention Decoder + Beam Search. The CTC candidates are known already, so the beam search also gathers
    //    the decoder scores of their prefixes it computes.
    std::vector<std::vector<int>> ctc_seqs;
    auto add_ctc = [&](const std::vector<int> &q) {
        if (std::find(ctc_seqs.begin(), ctc_seqs.end(), q) == ctc_seqs.end()) ctc_seqs.push_back(q);
    };
    add_ctc(disp_ctc.greedy_tokens);
    for (const auto &pb : disp_ctc.prefix_beams) add_ctc(pb.first);

    DecoderCrossCache cross;
    cross.build(*this, enc_out.data(), T_enc);
    KVPool pool;
    pool.init(cfg_.decoder_layers, cfg_.d, cfg_.heads);
    std::vector<DecoderPartial> partial;
    auto beams = run_decoder_beam(*this, cross, T_enc, pool, ctc_seqs, partial);
    int64_t t5 = now_us();
    tm.decoder_ms = (t5 - t4) / 1000.0;

    for (const auto &b : beams) res.beams.emplace_back(decode_text(b.first), b.second);
    for (const auto &p : disp_ctc.prefix_beams) res.prefix.emplace_back(decode_text(p.first), p.second);

    // 6. Deduplicate candidates & joint rescoring
    std::vector<std::vector<int>> seqs;
    std::vector<std::string> sources;
    std::vector<float> known_dec;  // NaN if not from beams
    auto add_cand = [&](const std::vector<int> &q, const std::string &src, float dec_sc, bool has_dec) {
        for (size_t i = 0; i < seqs.size(); i++) {
            if (seqs[i] == q) {
                sources[i] += "+" + src;
                if (has_dec && std::isnan(known_dec[i])) known_dec[i] = dec_sc;
                return;
            }
        }
        seqs.push_back(q);
        sources.push_back(src);
        known_dec.push_back(has_dec ? dec_sc : std::numeric_limits<float>::quiet_NaN());
    };

    for (size_t j = 0; j < beams.size(); j++) add_cand(beams[j].first, "attb" + std::to_string(j), beams[j].second, true);
    add_cand(disp_ctc.greedy_tokens, "ctc", 0.0f, false);
    for (size_t j = 0; j < disp_ctc.prefix_beams.size(); j++) {
        add_cand(disp_ctc.prefix_beams[j].first, "ctcb" + std::to_string(j), 0.0f, false);
    }

    // Beam results carry their decoder score; the rest carry on from what the beam search gathered
    std::vector<std::vector<int>> need_dec;
    std::vector<DecoderPartial> need_partial;
    std::vector<size_t> need_idx;
    for (size_t i = 0; i < seqs.size(); i++) {
        if (!std::isnan(known_dec[i])) continue;
        const size_t e = std::find(ctc_seqs.begin(), ctc_seqs.end(), seqs[i]) - ctc_seqs.begin();
        need_idx.push_back(i);
        need_dec.push_back(seqs[i]);
        need_partial.push_back(partial[e]);
    }
    if (!need_dec.empty()) {
        auto extra_dec = run_decoder_scores(*this, cross, pool, need_dec, need_partial);
        for (size_t k = 0; k < need_idx.size(); k++) known_dec[need_idx[k]] = extra_dec[k];
    }

    auto ctc_sc = compute_ctc_scores(*this, enc_out.data(), T_enc, disp_ctc.lse, disp_ctc.blank_lp, seqs);

    int best_j = 0;
    float best_val = -1e30f;
    res.candidates.reserve(seqs.size());
    for (size_t i = 0; i < seqs.size(); i++) {
        Candidate c;
        c.tokens = seqs[i];
        c.text = decode_text(seqs[i]);
        c.decoder = known_dec[i];
        c.ctc = ctc_sc[i];
        c.sources = sources[i];
        float score = c.decoder + cfg_.w_ctc * c.ctc + cfg_.b_len * (float)c.tokens.size();
        if (score > best_val) {
            best_val = score;
            best_j = (int)i;
        }
        res.candidates.push_back(std::move(c));
    }
    res.text = res.candidates[best_j].text;
    int64_t t6 = now_us();
    tm.rescore_ms = (t6 - t5) / 1000.0;
    return res;
}

}  // namespace chibi_asr

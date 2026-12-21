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

struct StreamState {
    EncoderStreamCache enc_cache;
    CtcGreedyState kana_ctc;
    CtcGreedyState text_ctc;
    std::vector<float> audio_tail;
    int processed_enc_frames = 0;
};

Streamed Recognizer::stream(const float *samples, int n_samples, Timings *timings) {
    RecognizeOptions opt;
    opt.ctc_only = true;
    opt.streaming_enc = true;
    auto r = recognize(samples, n_samples, timings, opt);
    return Streamed{std::move(r.kana), std::move(r.ctc), r.frames};
}

void StreamStateDeleter::operator()(StreamState *p) const {
    delete p;
}

StreamPtr Recognizer::stream_create() const {
    // The incremental encoder keeps only left * chunk past frames; left 0 (all past) would need them all
    if (cfg_.stream_chunk <= 0 || cfg_.stream_left <= 0)
        throw std::runtime_error("incremental streaming needs stream chunk and left > 0");
    StreamPtr st(new StreamState());
    st->enc_cache.init(cfg_);
    // Streams start and end in `pad` seconds of silence, as recognize does. Without it, on the 10 test sentences
    // the streamed CTC was 9.4% off PyTorch fp32 and lost first and last words (2026-12-21): the first chunk has no
    // past and the last no audio after the speech.
    st->audio_tail.assign((size_t)std::lround(cfg_.pad * cfg_.sample_rate), 0.0f);
    return st;
}

bool Recognizer::stream_push_i16(StreamState &st, const int16_t *pcm, int n_samples, Streamed *out, Timings *timings) {
    constexpr float INV_32768 = 1.0f / 32768.0f;
    st.audio_tail.reserve(st.audio_tail.size() + n_samples);
    for (int i = 0; i < n_samples; i++) st.audio_tail.push_back((float)pcm[i] * INV_32768);

    // 1 chunk = stream_chunk (16) encoder frames = 64 mel frames (+ 3 lookahead mel frames)
    // Required samples for `C` encoder frames: mel_needed = 4*C + 3, samples_needed = (mel_needed - 1)*hop + window
    const int C = cfg_.stream_chunk;  // 16
    const int mel_needed = 4 * C + 3;  // 67
    const int samples_needed = (mel_needed - 1) * cfg_.hop + cfg_.window;  // 66*160 + 400 = 10960
    const int step_samples = 4 * C * cfg_.hop;  // 64 * 160 = 10240 (0.64s)

    bool produced = false;
    while ((int)st.audio_tail.size() >= samples_needed) {
        int64_t t0 = now_us();
        AlignedBuf<float> mel((size_t)mel_needed * cfg_.n_mels);
        compute_log_mel(st.audio_tail.data(), samples_needed, cfg_, hann_win_.data(), mel_fb_.data(),
                        tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
        int64_t t1 = now_us();

        AlignedBuf<float> x((size_t)C * cfg_.d);
        run_subsample_tiled(*this, mel.data(), mel_needed, x.data());
        int64_t t2 = now_us();

        run_conformer_encoder_chunk(*this, x.data(), C, st.enc_cache);
        int64_t t3 = now_us();

        // Kana CTC greedy
        {
            const auto &hw = tensor("head.weight");
            const float *hb = tensor("head.bias").f32();
            AlignedBuf<float> lg((size_t)C * hw.rows);
            linear_f32(x.data(), C, hw, hb, lg.data(), staging_, staging_bytes_);
            for (int t = 0; t < C; t++) st.kana_ctc.push_frame(lg.data() + (size_t)t * hw.rows, hw.rows);
        }
        // Display CTC greedy
        {
            const auto &tw = tensor("text_head.weight");
            const float *tb = tensor("text_head.bias").f32();
            AlignedBuf<float> lg((size_t)C * tw.rows);
            linear_quant(x.data(), C, tw, tb, lg.data(), staging_, staging_bytes_);
            for (int t = 0; t < C; t++) st.text_ctc.push_frame(lg.data() + (size_t)t * tw.rows, tw.rows);
        }
        int64_t t4 = now_us();

        if (timings) {
            timings->fbank_ms += (t1 - t0) / 1000.0;
            timings->subsample_ms += (t2 - t1) / 1000.0;
            timings->encoder_ms += (t3 - t2) / 1000.0;
            timings->ctc_ms += (t4 - t3) / 1000.0;
        }

        st.audio_tail.erase(st.audio_tail.begin(), st.audio_tail.begin() + step_samples);
        st.processed_enc_frames += C;
        produced = true;
    }

    if (out && produced) {
        out->kana = decode_kana(st.kana_ctc.tokens);
        out->ctc = decode_text(st.text_ctc.tokens);
        out->frames = st.processed_enc_frames;
    }
    return produced;
}

bool Recognizer::stream_flush(StreamState &st, Streamed *out, Timings *timings) {
    const std::vector<int16_t> tail((size_t)std::lround(cfg_.pad * cfg_.sample_rate), 0);
    stream_push_i16(st, tail.data(), (int)tail.size(), nullptr, timings);
    int rem_enc = encoder_frames((int)st.audio_tail.size());
    if (rem_enc <= 0) {
        if (out) {
            out->kana = decode_kana(st.kana_ctc.tokens);
            out->ctc = decode_text(st.text_ctc.tokens);
            out->frames = st.processed_enc_frames;
        }
        return false;
    }
    int64_t t0 = now_us();
    int T_mel = ((int)st.audio_tail.size() - cfg_.window) / cfg_.hop + 1;
    AlignedBuf<float> mel((size_t)T_mel * cfg_.n_mels);
    compute_log_mel(st.audio_tail.data(), (int)st.audio_tail.size(), cfg_, hann_win_.data(), mel_fb_.data(),
                    tensor("fbank.mean").f32(), tensor("fbank.std").f32(), mel.data());
    int64_t t1 = now_us();

    AlignedBuf<float> x((size_t)rem_enc * cfg_.d);
    run_subsample_tiled(*this, mel.data(), T_mel, x.data());
    int64_t t2 = now_us();

    run_conformer_encoder_chunk(*this, x.data(), rem_enc, st.enc_cache);
    int64_t t3 = now_us();

    const auto &hw = tensor("head.weight");
    const float *hb = tensor("head.bias").f32();
    AlignedBuf<float> kl((size_t)rem_enc * hw.rows);
    linear_f32(x.data(), rem_enc, hw, hb, kl.data(), staging_, staging_bytes_);
    for (int t = 0; t < rem_enc; t++) st.kana_ctc.push_frame(kl.data() + (size_t)t * hw.rows, hw.rows);

    const auto &tw = tensor("text_head.weight");
    const float *tb = tensor("text_head.bias").f32();
    AlignedBuf<float> tl((size_t)rem_enc * tw.rows);
    linear_quant(x.data(), rem_enc, tw, tb, tl.data(), staging_, staging_bytes_);
    for (int t = 0; t < rem_enc; t++) st.text_ctc.push_frame(tl.data() + (size_t)t * tw.rows, tw.rows);
    int64_t t4 = now_us();

    if (timings) {
        timings->fbank_ms += (t1 - t0) / 1000.0;
        timings->subsample_ms += (t2 - t1) / 1000.0;
        timings->encoder_ms += (t3 - t2) / 1000.0;
        timings->ctc_ms += (t4 - t3) / 1000.0;
    }

    st.audio_tail.clear();
    st.processed_enc_frames += rem_enc;
    if (out) {
        out->kana = decode_kana(st.kana_ctc.tokens);
        out->ctc = decode_text(st.text_ctc.tokens);
        out->frames = st.processed_enc_frames;
    }
    return true;
}

}  // namespace chibi_asr

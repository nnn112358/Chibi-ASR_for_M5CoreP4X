// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4) - PC Host CLI
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> load_wav_16k(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open wav: " + path);
    char riff[12];
    f.read(riff, 12);
    if (!f || std::memcmp(riff, "RIFF", 4) != 0 || std::memcmp(riff + 8, "WAVE", 4) != 0)
        throw std::runtime_error("not a RIFF/WAVE file: " + path);

    uint16_t audio_fmt = 0, channels = 0, bits = 0;
    uint32_t sample_rate = 0;
    std::vector<uint8_t> pcm_bytes;

    while (f) {
        char id[4];
        uint32_t sz = 0;
        f.read(id, 4);
        f.read(reinterpret_cast<char *>(&sz), 4);
        if (!f) break;
        if (std::memcmp(id, "fmt ", 4) == 0) {
            std::vector<uint8_t> fmt(sz);
            f.read(reinterpret_cast<char *>(fmt.data()), sz);
            if (sz >= 16) {
                std::memcpy(&audio_fmt, fmt.data() + 0, 2);
                std::memcpy(&channels, fmt.data() + 2, 2);
                std::memcpy(&sample_rate, fmt.data() + 4, 4);
                std::memcpy(&bits, fmt.data() + 14, 2);
            }
        } else if (std::memcmp(id, "data", 4) == 0) {
            pcm_bytes.resize(sz);
            f.read(reinterpret_cast<char *>(pcm_bytes.data()), sz);
        } else {
            f.seekg(sz, std::ios::cur);
        }
        if (sz & 1) f.seekg(1, std::ios::cur);
    }

    if (audio_fmt != 1 || bits != 16 || channels < 1 || sample_rate == 0)
        throw std::runtime_error("unsupported wav format (need 16-bit PCM)");

    size_t n_frames = pcm_bytes.size() / (2 * channels);
    const int16_t *src = reinterpret_cast<const int16_t *>(pcm_bytes.data());
    std::vector<float> mono(n_frames);
    for (size_t i = 0; i < n_frames; i++) {
        float acc = 0.0f;
        for (uint16_t c = 0; c < channels; c++) acc += (float)src[i * channels + c] / 32768.0f;
        mono[i] = acc / (float)channels;
    }

    if (sample_rate == 16000) return mono;

    // Linear resample to 16 kHz
    size_t out_n = (size_t)std::llround((double)n_frames * 16000.0 / (double)sample_rate);
    std::vector<float> out(out_n);
    double step = (double)sample_rate / 16000.0;
    for (size_t i = 0; i < out_n; i++) {
        double pos = (double)i * step;
        size_t i0 = (size_t)pos;
        double frac = pos - (double)i0;
        size_t i1 = (i0 + 1 < n_frames) ? (i0 + 1) : (n_frames - 1);
        out[i] = (float)((1.0 - frac) * mono[i0] + frac * mono[i1]);
    }
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model.bin> <audio.wav> [--stream] [--inc-stream] [--ctc-only] [--threads N] [--dump-mel FILE] [--dump-enc FILE] [--dump-enc-stream FILE]\n", argv[0]);
        return 1;
    }
    std::string model_path = argv[1];
    std::string wav_path = argv[2];
    bool do_stream = false;
    bool do_inc_stream = false;
    bool ctc_only = false;
    int threads = 1;
    std::string dump_mel, dump_enc, dump_enc_stream;

    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--stream") do_stream = true;
        else if (a == "--inc-stream") do_inc_stream = true;
        else if (a == "--ctc-only") ctc_only = true;
        else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
        else if (a == "--dump-mel" && i + 1 < argc) dump_mel = argv[++i];
        else if (a == "--dump-enc" && i + 1 < argc) dump_enc = argv[++i];
        else if (a == "--dump-enc-stream" && i + 1 < argc) dump_enc_stream = argv[++i];
    }

    try {
        chibi_asr::set_num_threads(threads);
        auto buf = chibi_asr::load_model_file(model_path);
        chibi_asr::Recognizer rec(std::move(buf));
        auto wav = load_wav_16k(wav_path);

        if (!dump_mel.empty()) {
            int T = 0;
            auto mel = rec.debug_log_mel(wav.data(), (int)wav.size(), &T);
            std::ofstream out(dump_mel, std::ios::binary);
            out.write(reinterpret_cast<const char *>(mel.data()), mel.size() * sizeof(float));
            std::printf("Dumped mel [%d, %d] to %s\n", T, rec.config().n_mels, dump_mel.c_str());
        }
        if (!dump_enc.empty()) {
            int T = 0;
            auto enc = rec.debug_encode(wav.data(), (int)wav.size(), &T, 0, 0);
            std::ofstream out(dump_enc, std::ios::binary);
            out.write(reinterpret_cast<const char *>(enc.data()), enc.size() * sizeof(float));
            std::printf("Dumped enc [%d, %d] to %s\n", T, rec.config().d, dump_enc.c_str());
        }

        if (!dump_enc_stream.empty()) {
            int T = 0;
            auto enc = rec.debug_encode(wav.data(), (int)wav.size(), &T, rec.config().stream_chunk,
                                        rec.config().stream_left);
            std::ofstream out(dump_enc_stream, std::ios::binary);
            out.write(reinterpret_cast<const char *>(enc.data()), enc.size() * sizeof(float));
            std::printf("Dumped streaming enc [%d, %d] to %s\n", T, rec.config().d, dump_enc_stream.c_str());
        }

        double dur = (double)wav.size() / 16000.0;
        chibi_asr::Timings tm;

        if (do_inc_stream) {
            std::vector<int16_t> pcm(wav.size());
            for (size_t i = 0; i < wav.size(); i++) {
                float v = std::max(-1.0f, std::min(1.0f, wav[i]));
                pcm[i] = (int16_t)std::max(-32768L, std::min(32767L, std::lrintf(v * 32768.0f)));
            }
            auto st = rec.stream_create();
            chibi_asr::Streamed res;
            const int step = 3200;  // 0.2s pushes
            for (size_t pos = 0; pos < pcm.size(); pos += step) {
                int cnt = (int)std::min<size_t>(step, pcm.size() - pos);
                rec.stream_push_i16(*st, pcm.data() + pos, cnt, &res, &tm);
            }
            rec.stream_flush(*st, &res, &tm);
            std::printf("TEXT: %s\nKANA: %s\nCTC:  %s\nFRAMES: %d\n",
                        res.ctc.c_str(), res.kana.c_str(), res.ctc.c_str(), res.frames);
            std::printf("TIME: fbank=%.1f sub=%.1f enc=%.1f ctc=%.1f total=%.1f ms (dur=%.2fs RTF=%.3f)\n",
                        tm.fbank_ms, tm.subsample_ms, tm.encoder_ms, tm.ctc_ms, tm.total_ms(), dur,
                        dur > 0 ? (tm.total_ms() / 1000.0 / dur) : 0.0);
        } else if (do_stream) {
            auto res = rec.stream(wav.data(), (int)wav.size(), &tm);
            std::printf("TEXT: %s\nKANA: %s\nCTC:  %s\nFRAMES: %d\n",
                        res.ctc.c_str(), res.kana.c_str(), res.ctc.c_str(), res.frames);
            std::printf("TIME: fbank=%.1f sub=%.1f enc=%.1f ctc=%.1f total=%.1f ms (dur=%.2fs RTF=%.3f)\n",
                        tm.fbank_ms, tm.subsample_ms, tm.encoder_ms, tm.ctc_ms, tm.total_ms(), dur,
                        dur > 0 ? (tm.total_ms() / 1000.0 / dur) : 0.0);
        } else {
            chibi_asr::RecognizeOptions opt;
            opt.ctc_only = ctc_only;
            auto res = rec.recognize(wav.data(), (int)wav.size(), &tm, opt);
            std::printf("TEXT: %s\nKANA: %s\nCTC:  %s\nFRAMES: %d\n",
                        res.text.c_str(), res.kana.c_str(), res.ctc.c_str(), res.frames);
            for (size_t i = 0; i < res.candidates.size(); i++) {
                const auto &c = res.candidates[i];
                std::printf("  cand[%zu] dec=%.5f ctc=%.5f src=%s text=%s\n",
                            i, c.decoder, c.ctc, c.sources.c_str(), c.text.c_str());
            }
            std::printf("TIME: fbank=%.1f sub=%.1f enc=%.1f ctc=%.1f dec=%.1f rescore=%.1f total=%.1f ms (dur=%.2fs RTF=%.3f)\n",
                        tm.fbank_ms, tm.subsample_ms, tm.encoder_ms, tm.ctc_ms, tm.decoder_ms, tm.rescore_ms,
                        tm.total_ms(), dur, dur > 0 ? (tm.total_ms() / 1000.0 / dur) : 0.0);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}

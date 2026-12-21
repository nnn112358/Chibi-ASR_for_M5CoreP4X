// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "live.h"

#include "app_state.h"
#include "audio_in.h"

#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace corep4x {


// Live text while recording in FULL mode: recognizes all the audio so far again whenever the last pass is done.
// A pass takes about as long as the audio (RTF 0.9-1.3 on the CoreP4X, 2026-12-21), so the text trails the speech
// by one to two passes; the stop cancels the pass in flight (it ran up to 5 s past the stop before the final pass
// could start, 2026-12-22) and the pass after the stop gives the final text.
static void feed_live_full(LiveStream &live) {
    auto &st = app_state();
    if (live.gen != st.rec_gen.load()) {
        live.state.reset();
        live.gen = st.rec_gen.load();
        live.fed = 0;
    }
    constexpr int MIN_NEW = chibi_asr::SAMPLE_RATE / 2;
    const int n = rec_safe_samples();
    if (n - live.fed < MIN_NEW) return;
    const float g = st.agc ? agc_gain(rec_buffer(), n) : 1.0f;
    live.scratch.resize(n);
    scale_pcm(rec_buffer(), n, g, live.scratch.data());
    live.fed = n;
    chibi_asr::Timings t;
    chibi_asr::Result r;
    {
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        chibi_asr::RecognizeOptions opt;
        opt.keep_going = &st.recording;
        try {
            r = st.rec->recognize_i16(live.scratch.data(), n, &t, opt);
        } catch (const chibi_asr::Cancelled &) {
            return;
        }
    }
    if (!st.recording || live.gen != st.rec_gen.load()) return;  // the final pass is queued; keep its text
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        st.text = r.text;
        st.kana = r.kana;
    }
    show_timings(t, (double)n / chibi_asr::SAMPLE_RATE, "[LIVE FULL]");
    st.ui_dirty = true;
}

void feed_live(LiveStream &live) {
    auto &st = app_state();
    if (!st.recording) return;
    if (st.mode == MODE_FULL) {
        feed_live_full(live);
        return;
    }
    if (st.mode != MODE_STREAM) return;
    if (live.gen != st.rec_gen.load() || !live.state) {
        live.state = st.rec->stream_create();
        live.gen = st.rec_gen.load();
        live.fed = 0;
        live.peak = 0;
        live.t = chibi_asr::Timings{};
    }
    const int safe = rec_safe_samples();
    const int n = safe - live.fed;
    if (n < REC_CHUNK) return;
    const int16_t *src = rec_buffer() + live.fed;
    for (int i = 0; i < n; i++) live.peak = std::max(live.peak, std::abs((int)src[i]));
    // Gain from the peak so far: the whole recording's peak is unknown until it stops
    const float g = st.agc && live.peak > 0
        ? std::max(1.0f, std::min(32.0f, 0.7f * 32767.0f / (float)live.peak)) : 1.0f;
    live.scratch.resize(n);
    scale_pcm(src, n, g, live.scratch.data());
    live.fed = safe;
    chibi_asr::Streamed out;
    bool produced;
    {
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        produced = st.rec->stream_push_i16(*live.state, live.scratch.data(), n, &out, &live.t);
    }
    if (produced) {
        {
            std::lock_guard<std::mutex> lk(st.ui_mtx);
            st.text = out.ctc;
            st.kana = out.kana;
        }
        const double heard = (double)out.frames * 0.04;
        show_timings(live.t, heard, "[LIVE]");
        st.ui_dirty = true;
    }
}

// First pass of STREAM mode at the stop: the rest of the microphone samples and the closing silence, so the captions
// are final before the FULL pass replaces them.
void finish_live_stream(LiveStream &live) {
    auto &st = app_state();
    const int n = rec_safe_samples() - live.fed;
    const int16_t *src = rec_buffer() + live.fed;
    for (int i = 0; i < n; i++) live.peak = std::max(live.peak, std::abs((int)src[i]));
    const float g = st.agc && live.peak > 0
        ? std::max(1.0f, std::min(32.0f, 0.7f * 32767.0f / (float)live.peak)) : 1.0f;
    live.scratch.resize(std::max(n, 0));
    if (n > 0) scale_pcm(src, n, g, live.scratch.data());
    chibi_asr::Streamed out;
    {
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        if (n > 0) st.rec->stream_push_i16(*live.state, live.scratch.data(), n, nullptr, &live.t);
        st.rec->stream_flush(*live.state, &out, &live.t);
    }
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        st.text = out.ctc;
        st.kana = out.kana;
    }
    show_timings(live.t, (double)out.frames * 0.04, "[STREAM]");
    set_status("FULL で再認識中...");
    st.ui_dirty = true;
    vTaskDelay(pdMS_TO_TICKS(60));  // lets ui_task draw the first pass before FULL takes both cores
}

}  // namespace corep4x

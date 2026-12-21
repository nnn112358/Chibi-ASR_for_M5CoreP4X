// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "audio_in.h"

#include <M5Unified.h>
#include <esp_heap_caps.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <atomic>
#include <cmath>

namespace corep4x {

namespace {
int16_t *g_buf = nullptr;
constexpr int CAP = REC_RATE * REC_MAX_SECONDS;
std::atomic<bool> g_want{false};
std::atomic<bool> g_active{false};
std::atomic<int> g_queued{0};
std::atomic<int> g_safe{0};
std::atomic<float> g_level{-90.0f};

void update_level(const int16_t *p, int n) {
    int64_t acc = 0;
    for (int i = 0; i < n; i++) acc += (int32_t)p[i] * p[i];
    float rms = std::sqrt((float)acc / (float)std::max(1, n)) / 32768.0f;
    g_level.store(20.0f * std::log10(std::max(rms, 1e-5f)));
}

// M5.Mic.record() はキュー 2 段: 呼び出しが返った時点で 2 つ前のチャンクは書き込み完了
void rec_task(void *) {
    while (true) {
        if (!g_want.load()) {
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        int q = g_queued.load();
        if (q + REC_CHUNK > CAP) {
            g_want.store(false);
            continue;
        }
        if (M5.Mic.record(g_buf + q, REC_CHUNK, REC_RATE)) {
            q += REC_CHUNK;
            g_queued.store(q);
            int safe = std::max(0, q - 2 * REC_CHUNK);
            if (safe > g_safe.load()) {
                update_level(g_buf + safe - REC_CHUNK > g_buf ? g_buf + safe - REC_CHUNK : g_buf,
                             std::min(REC_CHUNK, safe));
                g_safe.store(safe);
            }
        } else {
            vTaskDelay(1);
        }
    }
}
}  // namespace

bool audio_begin() {
    g_buf = static_cast<int16_t *>(heap_caps_malloc((size_t)CAP * sizeof(int16_t), MALLOC_CAP_SPIRAM));
    if (!g_buf) return false;
    auto mc = M5.Mic.config();
    mc.sample_rate = REC_RATE;
    // M5Unified's mic_task runs at priority 2 and 64 ms of DMA buffers. Under the live recognition (priority 5 on both
    // cores) it got only 64-67% of 10 s of audio, the rest dropped, against 100% in FAST (PC beeps, 2026-12-22)
    mc.task_priority = 7;
    mc.dma_buf_len = 256;
    mc.dma_buf_count = 16;
    M5.Mic.config(mc);
    if (!M5.Mic.begin()) return false;
    xTaskCreatePinnedToCore(rec_task, "asr_rec", 4096, nullptr, 6, nullptr, 1);
    return true;
}

void rec_start() {
    g_queued.store(0);
    g_safe.store(0);
    g_level.store(-90.0f);
    g_active.store(true);
    g_want.store(true);
}

int rec_stop() {
    g_want.store(false);
    // rec_task が最後の record() から抜けるのを待ってから DMA 完了を待つ
    vTaskDelay(pdMS_TO_TICKS(20));
    while (M5.Mic.isRecording()) vTaskDelay(pdMS_TO_TICKS(5));
    g_safe.store(g_queued.load());
    g_active.store(false);
    return g_safe.load();
}

bool rec_active() { return g_active.load() && g_want.load(); }
int rec_safe_samples() { return g_safe.load(); }
const int16_t *rec_buffer() { return g_buf; }
float rec_level_db() { return g_level.load(); }

bool mic_record_stereo(int16_t *dst, int frames) {
    if (g_want.load() || g_active.load()) return false;
    if (!M5.Mic.record(dst, (size_t)frames * 2, REC_RATE, true)) return false;
    while (M5.Mic.isRecording()) vTaskDelay(pdMS_TO_TICKS(5));
    return true;
}

}  // namespace corep4x

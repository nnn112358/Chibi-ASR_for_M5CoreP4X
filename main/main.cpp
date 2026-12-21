// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "app_state.h"
#include "audio_in.h"
#include "bench.h"
#include "live.h"
#include "net.h"
#include "serial_proto.h"
#include "ui.h"

#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"

#include <M5Unified.h>
#include <driver/usb_serial_jtag.h>
#include <esp32p4/rom/cache.h>
#include <esp_chip_info.h>
#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_psram.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/task.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace corep4x {

static const char *TAG = "corep4x";

AppState &app_state() {
    static AppState st;
    return st;
}

void set_status(const std::string &s) {
    auto &st = app_state();
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        st.status = s;
    }
    st.ui_dirty = true;
}

void set_result(const std::string &text, const std::string &kana, const std::string &headline,
                const std::string &detail) {
    auto &st = app_state();
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        st.text = text;
        st.kana = kana;
        st.headline = headline;
        st.detail = detail;
    }
    st.ui_dirty = true;
}

float agc_gain(const int16_t *pcm, int n) {
    int peak = 0;
    for (int i = 0; i < n; i++) peak = std::max(peak, std::abs((int)pcm[i]));
    if (peak <= 0) return 1.0f;
    return std::max(1.0f, std::min(32.0f, 0.7f * 32767.0f / (float)peak));
}

void scale_pcm(const int16_t *src, int n, float gain, int16_t *dst) {
    for (int i = 0; i < n; i++) {
        long v = std::lrintf((float)src[i] * gain);
        dst[i] = (int16_t)std::max(-32768L, std::min(32767L, v));
    }
}

void apply_mode(RunMode m) {
    auto &st = app_state();
    st.mode = m;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "モード: %s%s", mode_label(m), st.low_mem ? " + ECO" : "");
    set_status(buf);
}

void apply_low_memory(bool en) {
    auto &st = app_state();
    {
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        st.low_mem = en;
        if (st.rec) st.rec->set_low_memory(en);
        else chibi_asr::set_low_memory(en);
    }
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s (SRAM %uKB空き)", en ? "ECO モード" : "通常モード",
                  (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
    set_status(buf);
}

bool start_recording() {
    auto &st = app_state();
    if (st.recording || st.busy || !st.model_ok) return false;
    rec_start();
    st.rec_gen++;
    st.recording = true;
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        st.text.clear();
        st.kana.clear();
    }
    set_status(st.mode == MODE_STREAM ? "録音中（リアルタイム字幕）"
               : st.mode == MODE_FULL ? "録音中（FULL で逐次認識）" : "録音中...");
    return true;
}

int stop_recording(bool from_serial, RunMode mode) {
    auto &st = app_state();
    if (!st.recording) return 0;
    const int n = rec_stop();
    st.recording = false;
    if (n <= 0) {
        set_status("録音が空です");
        return 0;
    }
    auto *job = new AsrJob();
    job->pcm.resize(n);
    const float g = st.agc ? agc_gain(rec_buffer(), n) : 1.0f;
    scale_pcm(rec_buffer(), n, g, job->pcm.data());
    job->mode = mode;
    job->from_serial = from_serial;
    st.busy = true;
    set_status("認識中...");
    xQueueSend(st.job_queue, &job, portMAX_DELAY);
    return n;
}

void toggle_recording() {
    auto &st = app_state();
    if (st.recording) stop_recording(false, st.mode);
    else start_recording();
}

void show_timings(const chibi_asr::Timings &t, double dur, const char *tag) {
    const double rtf = dur > 0 ? t.total_ms() / 1000.0 / dur : 0.0;
    char head[128], det[160];
    std::snprintf(head, sizeof(head), "%s 総 %.2fs / 音声 %.2fs  RTF %.2f", tag, t.total_ms() / 1000.0, dur, rtf);
    std::snprintf(det, sizeof(det), "Fbank %.0f + Sub %.0f + Enc %.0f + CTC %.0f + Dec %.0f + 再 %.0f ms",
                  t.fbank_ms, t.subsample_ms, t.encoder_ms, t.ctc_ms, t.decoder_ms, t.rescore_ms);
    std::lock_guard<std::mutex> lk(app_state().ui_mtx);
    app_state().headline = head;
    app_state().detail = det;
}

namespace {

std::string time_line(const chibi_asr::Timings &t, double dur, size_t psram_before) {
    const size_t min_psram = chibi_asr::mem_min_free_psram();
    const size_t work_psram = psram_before > min_psram ? psram_before - min_psram : 0;
    const double rtf = dur > 0 ? t.total_ms() / 1000.0 / dur : 0.0;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                "@TIME fbank=%.1f sub=%.1f enc=%.1f ctc=%.1f dec=%.1f rescore=%.1f total=%.1f audio_s=%.3f "
                "rtf=%.3f lowmem=%d pie=%d threads=%d work_psram=%u min_psram=%u min_int=%u free_int=%u "
                "free_psram=%u\n",
                t.fbank_ms, t.subsample_ms, t.encoder_ms, t.ctc_ms, t.decoder_ms, t.rescore_ms, t.total_ms(), dur,
                rtf, app_state().low_mem ? 1 : 0, chibi_asr::pie_is_enabled() ? 1 : 0,
                chibi_asr::get_num_threads(), (unsigned)work_psram, (unsigned)min_psram,
                (unsigned)chibi_asr::mem_min_free_internal(),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    return buf;
}


// One job: FULL / FAST run recognize, stream_only runs the incremental streaming encoder over the whole PCM.
void run_job(AsrJob &job) {
    auto &st = app_state();
    const double dur = (double)job.pcm.size() / chibi_asr::SAMPLE_RATE;
    chibi_asr::Timings t;
    const size_t psram_before = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    chibi_asr::mem_reset_peak();
    std::string text, kana, ctc;
    int frames = 0;
    const char *tag = "";
    {
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        if (job.stream_only) {
            auto ss = st.rec->stream_create();
            chibi_asr::Streamed out;
            st.rec->stream_push_i16(*ss, job.pcm.data(), (int)job.pcm.size(), &out, &t);
            st.rec->stream_flush(*ss, &out, &t);
            text = out.ctc;
            ctc = out.ctc;
            kana = out.kana;
            frames = out.frames;
            tag = "[STREAM]";
        } else {
            chibi_asr::RecognizeOptions opt;
            opt.ctc_only = job.mode == MODE_FAST;
            auto r = st.rec->recognize_i16(job.pcm.data(), (int)job.pcm.size(), &t, opt);
            text = r.text;
            ctc = r.ctc;
            kana = r.kana;
            frames = r.frames;
            tag = opt.ctc_only ? "[FAST]" : job.mode == MODE_STREAM ? "[2パス FULL]" : "[FULL]";
        }
        chibi_asr::mem_sample_peak();
    }
    if (job.from_serial || job.reply) {
        std::string lines = "@RESULT " + std::to_string(frames) + "\t" + text + "\t" + kana + "\t" + ctc + "\n" +
                            time_line(t, dur, psram_before);
        if (job.reply) {
            job.reply->body = std::move(lines);
        } else {
            std::fwrite(lines.data(), 1, lines.size(), stdout);
            std::fflush(stdout);
        }
    }
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        st.text = text.empty() ? "（認識結果なし）" : text;
        st.kana = kana;
    }
    show_timings(t, dur, tag);
    char sbuf[96];
    std::snprintf(sbuf, sizeof(sbuf), "完了 %s  PSRAM %.1fMB空き", tag,
                  heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1048576.0);
    set_status(sbuf);
}

void asr_worker_task(void *) {
    auto &st = app_state();
    LiveStream live;
    while (true) {
        AsrJob *job = nullptr;
        if (xQueueReceive(st.job_queue, &job, pdMS_TO_TICKS(20)) == pdTRUE && job) {
            std::unique_ptr<AsrJob> guard(job);
            if (job->mode == MODE_STREAM && !job->stream_only && live.state && live.gen == st.rec_gen.load()) {
                try {
                    finish_live_stream(live);
                } catch (const std::exception &e) {
                    set_status(std::string("字幕エラー: ") + e.what());
                }
            }
            live.state.reset();
            live.gen = -1;
            try {
                if (job->bench) {
                    std::lock_guard<std::mutex> lk(st.rec_mtx);
                    auto b = run_matmul_bench();
                    std::printf("@BENCH raw_1c=%.3f raw_2c=%.3f c_1core=%.3f pie_1core=%.3f pie_2core=%.3f "
                                "psram_mbs=%.1f\n", b.raw_pie_1c_gmacs, b.raw_pie_2c_gmacs, b.c_1core_gmacs,
                                b.pie_1core_gmacs, b.pie_2core_gmacs, b.psram_copy_mbs);
                    std::fflush(stdout);
                } else {
                    if (!st.rec) throw std::runtime_error("model not loaded");
                    run_job(*job);
                }
            } catch (const std::exception &e) {
                if (job->reply) {
                    job->reply->body = std::string("@ERR ") + e.what() + "\n";
                } else if (job->from_serial) {
                    std::printf("@ERR %s\n", e.what());
                    std::fflush(stdout);
                }
                set_status(std::string("エラー: ") + e.what());
            }
            st.busy = false;
            st.ui_dirty = true;
            if (job->reply) xSemaphoreGive(job->reply->done);
            continue;
        }
        if (st.rec) {
            try {
                feed_live(live);
            } catch (const std::exception &e) {
                set_status(std::string("字幕エラー: ") + e.what());
                live.state.reset();
            }
        }
    }
}

void ui_task(void *) {
    auto &st = app_state();
    int64_t last_meter = 0;
    while (true) {
        const int64_t now = chibi_asr::now_us();
        // The level meter needs redrawing while recording even without new text
        if (st.recording && now - last_meter > 150000) {
            st.ui_dirty = true;
            last_meter = now;
        }
        if (st.ui_dirty.exchange(false)) draw_ui();
        vTaskDelay(pdMS_TO_TICKS(30));
    }
}

}  // namespace
}  // namespace corep4x

// L2 cache autoload over the weights: a miss also fetches the next lines. FULL recognition of a 3.6 s sentence took
// 4.55 s instead of 4.80 s on the CoreP4X (2026-12-21); L1 autoload made no difference. ESP-IDF has no API for it;
// the ROM functions are the ones its own cache code uses.
static void enable_weight_prefetch(const uint8_t *data, size_t size) {
    struct l1_dcache_l2_autoload_config c = {};
    c.order = CACHE_AUTOLOAD_POSITIVE;
    c.trigger = CACHE_AUTOLOAD_MISS_TRIGGER;
    c.ena0 = 1;
    c.addr0 = (uint32_t)(uintptr_t)data & ~127u;
    c.size0 = ((uint32_t)((uintptr_t)data + size - c.addr0) + 127u) & ~127u;
    Cache_Config_L2_Cache_Autoload(&c);
    Cache_Enable_L2_Cache_Autoload();
}

extern "C" void app_main() {
    using namespace corep4x;
    auto &st = app_state();

    usb_serial_jtag_driver_config_t usj_cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    usj_cfg.rx_buffer_size = 8192;
    usj_cfg.tx_buffer_size = 4096;
    usb_serial_jtag_driver_install(&usj_cfg);

    auto cfg = M5.config();
    cfg.internal_mic = true;
    cfg.internal_spk = false;  // ES8311 and ES7210 share I2S0
    M5.begin(cfg);
    M5.Display.setRotation(0);

    ESP_LOGI(TAG, "=== Chibi-ASR for M5CoreP4X Boot ===");
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    ESP_LOGI(TAG, "Chip rev=%d, cores=%d, PSRAM=%u bytes", ci.revision, ci.cores, (unsigned)esp_psram_get_size());

    st.status = "PIE 自己テスト中...";
    draw_ui();
    st.pie_ok = chibi_asr::pie_self_test(true);
    chibi_asr::set_num_threads(2);
    auto bench = run_matmul_bench();
    ESP_LOGI(TAG, "Bench: C_1c=%.3f PIE_1c=%.3f PIE_2c=%.3f GMAC/s (Q4 row), PSRAM=%.1f MB/s",
             bench.c_1core_gmacs, bench.pie_1core_gmacs, bench.pie_2core_gmacs, bench.psram_copy_mbs);

    st.status = "モデル展開中 (Flash -> PSRAM)...";
    draw_ui();
    try {
        const int64_t t0 = chibi_asr::now_us();
        auto model_buf = chibi_asr::load_model_partition("model");
        const double load_s = (chibi_asr::now_us() - t0) / 1e6;
        const size_t largest_int = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL);
        // 128 KiB left 46 KiB of internal SRAM free at idle (2026-12-21), under the 60 KiB the app needs
        const size_t staging = 64 * 1024;
        ESP_LOGI(TAG, "Model %u B in %.2f s, internal largest=%u, staging=%u", (unsigned)model_buf.size, load_s,
                 (unsigned)largest_int, (unsigned)staging);
        st.rec = std::make_unique<chibi_asr::Recognizer>(std::move(model_buf), staging, st.low_mem);
        enable_weight_prefetch(st.rec->model_data(), st.rec->model_bytes());
        st.model_ok = true;
        char head[128], det[160];
        std::snprintf(head, sizeof(head), "%s %s / 展開 %.1fs", st.rec->config().name.c_str(),
                      st.rec->config().version.c_str(), load_s);
        std::snprintf(det, sizeof(det), "PIE %.2f GMAC/s (2コア) | PSRAM 空き %.1f MB",
                      bench.pie_2core_gmacs, heap_caps_get_free_size(MALLOC_CAP_SPIRAM) / 1048576.0);
        st.headline = head;
        st.detail = det;
        st.status = st.pie_ok ? "待機中（ボタンで録音）" : "警告: PIE 失敗・C カーネルで動作";
    } catch (const std::exception &e) {
        st.model_ok = false;
        st.status = std::string("読込エラー: ") + e.what();
        ESP_LOGE(TAG, "Model load failed: %s", e.what());
    }

    if (!audio_begin()) {
        st.status = "マイク初期化に失敗しました";
        ESP_LOGE(TAG, "M5.Mic begin failed");
    }
    draw_ui();

    st.job_queue = xQueueCreate(4, sizeof(AsrJob *));
    xTaskCreatePinnedToCore(asr_worker_task, "chibi_asr", 32768, nullptr, 5, nullptr, 0);
    xTaskCreatePinnedToCore(serial_task, "chibi_ser", 12288, nullptr, 4, nullptr, 0);
    xTaskCreatePinnedToCore(ui_task, "chibi_ui", 8192, nullptr, 3, nullptr, 1);
    net_begin();

    while (true) {
        M5.update();
        auto t = M5.Touch.getDetail();
        if (t.wasClicked()) {
            handle_touch(t.x, t.y);
            st.ui_dirty = true;
        }
        vTaskDelay(pdMS_TO_TICKS(20));
    }
}

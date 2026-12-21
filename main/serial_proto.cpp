// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "serial_proto.h"
#include "app_state.h"
#include "audio_in.h"
#include "net.h"

#include "chibi_asr/kernels.h"

#include <driver/usb_serial_jtag.h>
#include <esp_chip_info.h>
#include <esp_heap_caps.h>
#include <esp_psram.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace corep4x {

std::string info_line() {
    auto &st = app_state();
    esp_chip_info_t ci;
    esp_chip_info(&ci);
    char buf[640];
    std::snprintf(buf, sizeof(buf),
                  "@INFO cores=%d rev=%d psram=%u pie=%d threads=%d model=%d name=%s version=%s mode=%s lowmem=%d "
                  "agc=%d recording=%d busy=%d model_bytes=%u staging=%u ip=%s free_int=%u largest_int=%u "
                  "free_psram=%u",
                  ci.cores, ci.revision, (unsigned)esp_psram_get_size(), chibi_asr::pie_is_enabled() ? 1 : 0,
                  chibi_asr::get_num_threads(), st.model_ok ? 1 : 0,
                  st.rec ? st.rec->config().name.c_str() : "-", st.rec ? st.rec->config().version.c_str() : "-",
                  mode_label(st.mode), st.low_mem ? 1 : 0, st.agc ? 1 : 0, st.recording ? 1 : 0, st.busy ? 1 : 0,
                  (unsigned)(st.rec ? st.rec->model_bytes() : 0), (unsigned)(st.rec ? st.rec->staging_bytes() : 0),
                  net_ip().c_str(), (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                  (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    return buf;
}

namespace {

void print_info() {
    std::printf("%s\n", info_line().c_str());
}

void handle_line(const std::string &line) {
    auto &st = app_state();
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;

    if (cmd == "PING") {
        std::printf("@PONG\n");
    } else if (cmd == "INFO") {
        print_info();
    } else if (cmd == "BENCH") {
        if (st.busy || st.recording) {
            std::printf("@ERR busy\n");
        } else {
            // On the recognition task: the kernels' stack buffers do not fit this task's stack
            auto *job = new AsrJob();
            job->bench = true;
            job->from_serial = true;
            st.busy = true;
            xQueueSend(st.job_queue, &job, portMAX_DELAY);
            return;
        }
    } else if (cmd == "MODE") {
        std::string arg;
        iss >> arg;
        std::transform(arg.begin(), arg.end(), arg.begin(), ::tolower);
        if (arg == "full") apply_mode(MODE_FULL);
        else if (arg == "fast") apply_mode(MODE_FAST);
        else if (arg == "stream") apply_mode(MODE_STREAM);
        else if (arg == "eco") apply_low_memory(true);
        else if (arg == "normal") apply_low_memory(false);
        else {
            std::printf("@ERR unknown mode (full|fast|stream|eco|normal)\n");
            std::fflush(stdout);
            return;
        }
        std::printf("@OK mode=%s lowmem=%d staging=%u free_int=%u largest_int=%u free_psram=%u\n",
                    mode_label(st.mode), st.low_mem ? 1 : 0, (unsigned)(st.rec ? st.rec->staging_bytes() : 0),
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                    (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                    (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    } else if (cmd == "PIE") {
        int en = 1;
        iss >> en;
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        chibi_asr::pie_set_enabled(en != 0 && st.pie_ok);
        std::printf("@OK pie=%d\n", chibi_asr::pie_is_enabled() ? 1 : 0);
    } else if (cmd == "THREADS") {
        int thr = 2;
        iss >> thr;
        std::lock_guard<std::mutex> lk(st.rec_mtx);
        chibi_asr::set_num_threads(thr);
        std::printf("@OK threads=%d\n", chibi_asr::get_num_threads());
    } else if (cmd == "AGC") {
        int en = 1;
        iss >> en;
        st.agc = en != 0;
        st.ui_dirty = true;
        std::printf("@OK agc=%d\n", st.agc ? 1 : 0);
    } else if (cmd == "MIC_TEST") {
        int ms = 3000;
        iss >> ms;
        ms = std::max(200, std::min(ms, (REC_MAX_SECONDS - 1) * 1000));
        if (!start_recording()) {
            std::printf("@ERR cannot record now (busy or no model)\n");
        } else {
            vTaskDelay(pdMS_TO_TICKS(ms));
            const int n = stop_recording(true, MODE_FULL);
            const int16_t *p = rec_buffer();
            int peak = 0;
            double acc = 0.0;
            for (int i = 0; i < n; i++) {
                peak = std::max(peak, std::abs((int)p[i]));
                acc += (double)p[i] * p[i];
            }
            const double rms = n > 0 ? std::sqrt(acc / n) / 32768.0 : 0.0;
            std::printf("@MIC samples=%d rms_dbfs=%.1f peak=%d agc_gain=%.2f\n", n,
                        20.0 * std::log10(std::max(rms, 1e-6)), peak, st.agc ? agc_gain(p, n) : 1.0f);
        }
    } else {
        std::printf("@ERR unknown cmd: %s\n", cmd.c_str());
    }
    std::fflush(stdout);
}

}  // namespace

void serial_task(void *) {
    std::string line;
    uint8_t buf[256];
    while (true) {
        const int n = usb_serial_jtag_read_bytes(buf, sizeof(buf), pdMS_TO_TICKS(50));
        for (int i = 0; i < n; i++) {
            const char ch = (char)buf[i];
            if (ch == '\n' || ch == '\r') {
                if (!line.empty()) {
                    handle_line(line);
                    line.clear();
                }
            } else if (line.size() < 256) {
                line.push_back(ch);
            }
        }
    }
}

}  // namespace corep4x

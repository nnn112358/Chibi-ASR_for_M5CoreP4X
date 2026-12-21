// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "chibi_asr/chibi_asr.h"

#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace corep4x {

// 認識モード: FULL = デコーダ + CTC リスコア / FAST = CTC のみ / STREAM = 発話中字幕 + 停止後 FULL
enum RunMode : int {
    MODE_FULL = 0,
    MODE_FAST = 1,
    MODE_STREAM = 2,
};

inline const char *mode_label(RunMode m) {
    switch (m) {
        case MODE_FULL:   return "FULL";
        case MODE_FAST:   return "FAST";
        case MODE_STREAM: return "STREAM";
    }
    return "FULL";
}

inline uint32_t mode_color(RunMode m) {
    switch (m) {
        case MODE_FULL:   return 0x334155u;
        case MODE_FAST:   return 0xB45309u;
        case MODE_STREAM: return 0x1D4ED8u;
    }
    return 0x334155u;
}

// HTTP の認識要求: ワーカーが body に @RESULT / @TIME（失敗時は @ERR）を書いて done を渡す
struct JobReply {
    std::string body;
    SemaphoreHandle_t done = nullptr;
};

// 認識ジョブ（UI 録音停止 or シリアル / HTTP の PCM アップロード）
struct AsrJob {
    JobReply *reply = nullptr;
    std::vector<int16_t> pcm;   // 16 kHz mono
    RunMode mode = MODE_FULL;
    bool from_serial = false;
    bool stream_only = false;   // シリアル: ストリーミング Encoder の CTC のみ (rec.stream 相当)
    bool bench = false;         // シリアル: BENCH（pcm は空）
};

struct AppState {
    std::unique_ptr<chibi_asr::Recognizer> rec;
    bool pie_ok = false;
    bool model_ok = false;
    bool low_mem = false;
    bool agc = true;            // 録音のピーク正規化（マイク音量が小さいため）
    RunMode mode = MODE_STREAM;

    std::atomic<bool> recording{false};
    std::atomic<int> rec_gen{0};    // 録音開始ごとに +1（ストリーミング状態のリセット合図）
    std::atomic<bool> busy{false};
    std::atomic<bool> ui_dirty{true};

    std::string status = "起動中...";
    std::string text;           // 表示テキスト
    std::string kana;           // 読み
    std::string detail;         // 計測
    std::string headline;
    float level_db = -90.0f;

    std::mutex ui_mtx;
    std::mutex rec_mtx;         // Recognizer の排他
    QueueHandle_t job_queue = nullptr;
};

AppState &app_state();
void set_status(const std::string &s);
void set_result(const std::string &text, const std::string &kana, const std::string &headline,
                const std::string &detail);
void toggle_recording();
bool start_recording();
// 録音を止めて認識ジョブを投入する。戻り値は録音サンプル数
int stop_recording(bool from_serial, RunMode mode);
// AGC: ピークを 0.7 FS に正規化（最大 32 倍）した 16 kHz PCM
float agc_gain(const int16_t *pcm, int n);
// dst = src * gain（int16 に飽和）
void scale_pcm(const int16_t *src, int n, float gain, int16_t *dst);
// 処理時間を画面の見出しと詳細に出す（dur は音声の秒数）
void show_timings(const chibi_asr::Timings &t, double dur, const char *tag);
void apply_mode(RunMode m);
void apply_low_memory(bool en);

}  // namespace corep4x

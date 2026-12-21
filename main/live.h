// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
// 録音中のライブ字幕（STREAM: 逐次エンコーダ、FULL: 全体の再認識）
#pragma once
#include "chibi_asr/chibi_asr.h"

#include <cstdint>
#include <vector>

namespace corep4x {

// Live captions while recording in STREAM mode: feeds new microphone samples to the incremental encoder.
struct LiveStream {
    chibi_asr::StreamPtr state;
    int gen = -1;
    int fed = 0;
    int peak = 0;
    std::vector<int16_t> scratch;
    chibi_asr::Timings t;
};

// 新しいマイク音声を字幕に反映する。録音中でなければ何もしない
void feed_live(LiveStream &live);
// STREAM モードの停止時: 残りの音声と末尾の無音を流して 1 パス目を確定させる
void finish_live_stream(LiveStream &live);

}  // namespace corep4x

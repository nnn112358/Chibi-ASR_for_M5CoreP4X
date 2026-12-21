// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>

namespace corep4x {

constexpr int REC_RATE = 16000;
constexpr int REC_MAX_SECONDS = 20;
constexpr int REC_CHUNK = 1600;  // 0.1 s

// ES7210 マイク (M5.Mic) の 16 kHz モノラル録音。PSRAM リングではなく線形バッファ（最大 20 秒）。
bool audio_begin();
void rec_start();
// 録音を止めて DMA 完了まで待つ。戻り値は確定サンプル数
int rec_stop();
bool rec_active();
// DMA が書き終えた（読み出し安全な）サンプル数
int rec_safe_samples();
const int16_t *rec_buffer();
// Diagnosis: `frames` stereo frames (L, R interleaved) straight from the codec, without the mono average
bool mic_record_stereo(int16_t *dst, int frames);
float rec_level_db();

}  // namespace corep4x

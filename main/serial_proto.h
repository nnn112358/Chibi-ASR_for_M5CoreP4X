// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// USB Serial/JTAG 制御コマンド（音声のやり取りは LAN の HTTP: net.h）
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace corep4x {

void serial_task(void *);
// The @INFO line: board, model, settings, network and memory
std::string info_line();

}  // namespace corep4x

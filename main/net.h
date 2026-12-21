// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// 有線 LAN（IP101GRI, DHCP）と HTTP サーバ: 録音の取り出し・左右別録音・WAV を送っての認識
#include <string>

namespace corep4x {

void net_begin();
std::string net_ip();  // "-" until DHCP gives an address

}  // namespace corep4x

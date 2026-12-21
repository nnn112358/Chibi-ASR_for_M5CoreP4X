// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#pragma once
// PIE / Q4_1 per-row 行列積 / PSRAM マイクロベンチマーク

namespace corep4x {

struct BenchResult {
    double c_1core_gmacs = 0;    // Q4_1 per-row matmul, C kernel, 1 core
    double pie_1core_gmacs = 0;  // Q4_1 per-row matmul, PIE, 1 core
    double pie_2core_gmacs = 0;  // Q4_1 per-row matmul, PIE, 2 cores
    double raw_pie_1c_gmacs = 0; // int8 GEMV kernel alone on SRAM data
    double raw_pie_2c_gmacs = 0;
    double psram_copy_mbs = 0;
};

// Restores the PIE and thread settings it changes.
BenchResult run_matmul_bench();

}  // namespace corep4x

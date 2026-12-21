// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "ui.h"
#include "audio_in.h"

#include <M5Unified.h>
#include <lgfx/v1/lgfx_fonts.hpp>

#include <cstdio>

namespace corep4x {
namespace {

constexpr uint32_t COL_BG     = 0x10141Cu;
constexpr uint32_t COL_HEADER = 0x161D2Au;
constexpr uint32_t COL_CARD   = 0x1B2230u;
constexpr uint32_t COL_ACCENT = 0x3B82F6u;
constexpr uint32_t COL_OK     = 0x22C55Eu;
constexpr uint32_t COL_WARN   = 0xF59E0Bu;
constexpr uint32_t COL_ERR    = 0xEF4444u;
constexpr uint32_t COL_TEXT   = 0xF1F5F9u;
constexpr uint32_t COL_SUB    = 0x94A3B8u;
constexpr uint32_t COL_REC    = 0xDC2626u;

int utf8_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x6) return 2;
    if ((c >> 4) == 0xE) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

// 幅 w に収まるよう UTF-8 文字単位で折り返して最大 max_lines 行描画（末尾優先: 新しい字幕が見えるように）
void draw_wrapped(lgfx::LovyanGFX &d, const std::string &s, int x, int y, int w, int line_h, int max_lines) {
    std::vector<std::string> lines;
    std::string cur;
    for (size_t i = 0; i < s.size();) {
        int n = utf8_len((unsigned char)s[i]);
        std::string ch = s.substr(i, n);
        i += n;
        if (d.textWidth((cur + ch).c_str()) > w) {
            lines.push_back(cur);
            cur.clear();
        }
        cur += ch;
    }
    if (!cur.empty()) lines.push_back(cur);
    size_t start = lines.size() > (size_t)max_lines ? lines.size() - max_lines : 0;
    for (size_t i = start; i < lines.size(); i++) {
        d.setCursor(x, y + (int)(i - start) * line_h);
        d.print(lines[i].c_str());
    }
}

// The whole screen is drawn off screen and sent in one transfer: clearing and redrawing on the panel itself
// flickered at every update (every 150 ms while recording).
M5Canvas *frame_canvas() {
    static M5Canvas *c = nullptr;
    if (!c) {
        c = new M5Canvas(&M5.Display);
        c->setPsram(true);
        c->setColorDepth(16);
        if (!c->createSprite(M5.Display.width(), M5.Display.height())) {
            delete c;
            c = nullptr;
        }
    }
    return c;
}

}  // namespace

void draw_ui() {
    auto &st = app_state();
    std::lock_guard<std::mutex> lk(st.ui_mtx);
    M5Canvas *canvas = frame_canvas();
    if (!canvas) {
        M5.Display.fillScreen(COL_ERR);
        return;
    }
    auto &d = *canvas;
    const int W = d.width();
    const int H = d.height();
    d.fillScreen(COL_BG);

    // ヘッダ
    d.fillRect(0, 0, W, 56, COL_HEADER);
    d.setFont(&fonts::lgfxJapanGothic_24);
    d.setTextColor(COL_TEXT);
    d.setCursor(10, 16);
    d.print("chibi-asr");

    d.setFont(&fonts::Font2);
    d.setTextDatum(middle_center);
    d.fillRoundRect(170, 10, 140, 36, 8, mode_color(st.mode));
    d.setTextColor(COL_TEXT);
    d.drawString(mode_label(st.mode), 240, 28);

    d.fillRoundRect(320, 10, 148, 36, 8, st.agc ? 0x15803Du : 0x334155u);
    d.setTextColor(st.agc ? COL_TEXT : COL_SUB);
    d.drawString(st.agc ? "AGC ON" : "AGC OFF", 394, 28);
    d.setTextDatum(top_left);

    // ステータス + レベルメータ
    d.fillRoundRect(12, 64, W - 24, 52, 10, COL_CARD);
    d.setFont(&fonts::lgfxJapanGothic_20);
    d.setTextColor(st.model_ok ? (st.recording ? COL_REC : COL_OK) : COL_ERR);
    d.setClipRect(22, 68, W - 44, 24);
    d.setCursor(22, 70);
    d.print(st.status.c_str());
    d.clearClipRect();
    {
        float lv = st.recording ? rec_level_db() : -90.0f;
        int bw = W - 44;
        int fill = (int)((lv + 70.0f) / 70.0f * bw);
        fill = std::max(0, std::min(bw, fill));
        d.fillRect(22, 98, bw, 10, 0x0B1220u);
        d.fillRect(22, 98, fill, 10, lv > -12.0f ? COL_ERR : (lv > -30.0f ? COL_OK : COL_ACCENT));
    }

    // 認識結果カード
    d.fillRoundRect(12, 124, W - 24, 214, 10, COL_CARD);
    d.setFont(&fonts::lgfxJapanGothic_24);
    d.setTextColor(COL_TEXT);
    draw_wrapped(d, st.text, 22, 134, W - 44, 30, 5);
    d.setFont(&fonts::lgfxJapanGothic_16);
    d.setTextColor(COL_SUB);
    draw_wrapped(d, st.kana, 22, 290, W - 44, 20, 2);

    // 計測
    d.setFont(&fonts::lgfxJapanGothic_20);
    d.setTextColor(COL_WARN);
    d.setCursor(22, 348);
    d.print(st.headline.c_str());
    d.setFont(&fonts::lgfxJapanGothic_16);
    d.setTextColor(COL_SUB);
    d.setClipRect(22, 374, W - 44, 22);
    d.setCursor(22, 376);
    d.print(st.detail.c_str());
    d.clearClipRect();

    // 録音ボタン
    const bool rec = st.recording;
    const bool busy = st.busy;
    d.fillRoundRect(12, H - 76, W - 24, 64, 12, rec ? COL_REC : (busy ? 0x334155u : COL_ACCENT));
    d.setFont(&fonts::lgfxJapanGothic_24);
    d.setTextColor(COL_TEXT);
    d.setTextDatum(middle_center);
    d.drawString(rec ? "■ 停止して認識" : (busy ? "認識中..." : "● 録音開始"), W / 2, H - 44);
    d.setTextDatum(top_left);
    d.pushSprite(0, 0);
}

void handle_touch(int tx, int ty) {
    auto &st = app_state();
    const int H = M5.Display.height();
    if (ty < 56) {
        if (tx >= 166 && tx < 314 && !st.recording && !st.busy) {
            st.mode = (RunMode)(((int)st.mode + 1) % 3);
        } else if (tx >= 316) {
            st.agc = !st.agc;
        }
        st.ui_dirty = true;
    } else if (ty >= H - 80) {
        toggle_recording();
    }
}

}  // namespace corep4x

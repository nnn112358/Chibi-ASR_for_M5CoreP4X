// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "net.h"

#include "app_state.h"
#include "audio_in.h"
#include "chibi_asr/kernels.h"

#include <M5Unified.h>
#include <utility/M5IOE1_Class.hpp>
#include <driver/gpio.h>
#include <esp_eth.h>
#include <esp_event.h>
#include <esp_chip_info.h>
#include <esp_heap_caps.h>
#include <esp_http_server.h>
#include <esp_log.h>
#include <esp_netif.h>
#include <esp_psram.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace corep4x {

namespace {

const char *TAG = "net";

// CoreP4X wiring (docs.m5stack.com/en/arduino/corep4x/ethernet): IP101GRI, the PHY drives the 50 MHz RMII clock
constexpr int PIN_MDC = 31, PIN_MDIO = 36, PIN_REF_CLK = 32;
constexpr int PIN_CRS_DV = 28, PIN_RXD0 = 29, PIN_RXD1 = 30;
constexpr int PIN_TX_EN = 33, PIN_TXD0 = 41, PIN_TXD1 = 35;
constexpr int PIN_PHY_RST = 52;

std::mutex g_ip_mtx;
std::string g_ip = "-";

void on_got_ip(void *, esp_event_base_t, int32_t, void *data) {
    const auto *ev = static_cast<ip_event_got_ip_t *>(data);
    char buf[32];
    std::snprintf(buf, sizeof(buf), IPSTR, IP2STR(&ev->ip_info.ip));
    {
        std::lock_guard<std::mutex> lk(g_ip_mtx);
        g_ip = buf;
    }
    ESP_LOGI(TAG, "http://%s/", buf);
    set_status(std::string("LAN: http://") + buf + "/");
}

void on_eth_event(void *, esp_event_base_t, int32_t id, void *) {
    if (id == ETHERNET_EVENT_DISCONNECTED) {
        std::lock_guard<std::mutex> lk(g_ip_mtx);
        g_ip = "-";
        ESP_LOGW(TAG, "link down");
    }
}

esp_err_t send_conflict(httpd_req_t *req, const char *msg) {
    httpd_resp_set_status(req, "409 Conflict");
    httpd_resp_set_type(req, "text/plain");
    return httpd_resp_send(req, msg, HTTPD_RESP_USE_STRLEN);
}

void put_wav_header(std::string &out, int frames, int ch) {
    const uint32_t data = (uint32_t)frames * ch * 2;
    auto u32 = [&](uint32_t v) { out.append(reinterpret_cast<const char *>(&v), 4); };
    auto u16 = [&](uint16_t v) { out.append(reinterpret_cast<const char *>(&v), 2); };
    out.append("RIFF");
    u32(36 + data);
    out.append("WAVEfmt ");
    u32(16);
    u16(1);
    u16((uint16_t)ch);
    u32(REC_RATE);
    u32((uint32_t)REC_RATE * ch * 2);
    u16((uint16_t)(ch * 2));
    u16(16);
    out.append("data");
    u32(data);
}

esp_err_t send_wav(httpd_req_t *req, const int16_t *pcm, int frames, int ch, const char *name) {
    std::string head;
    put_wav_header(head, frames, ch);
    char disp[96];
    std::snprintf(disp, sizeof(disp), "attachment; filename=\"%s\"", name);
    httpd_resp_set_type(req, "audio/wav");
    httpd_resp_set_hdr(req, "Content-Disposition", disp);
    httpd_resp_send_chunk(req, head.data(), head.size());
    const char *p = reinterpret_cast<const char *>(pcm);
    const size_t n = (size_t)frames * ch * 2;
    for (size_t off = 0; off < n; off += 8192) {
        if (httpd_resp_send_chunk(req, p + off, std::min<size_t>(8192, n - off)) != ESP_OK) return ESP_FAIL;
    }
    return httpd_resp_send_chunk(req, nullptr, 0);
}

int query_int(httpd_req_t *req, const char *key, int def) {
    char q[96], v[16];
    if (httpd_req_get_url_query_str(req, q, sizeof(q)) != ESP_OK) return def;
    if (httpd_query_key_value(q, key, v, sizeof(v)) != ESP_OK) return def;
    return std::atoi(v);
}

std::string query_str(httpd_req_t *req, const char *key, const char *def) {
    char q[96], v[16];
    if (httpd_req_get_url_query_str(req, q, sizeof(q)) != ESP_OK) return def;
    if (httpd_query_key_value(q, key, v, sizeof(v)) != ESP_OK) return def;
    return v;
}

esp_err_t h_index(httpd_req_t *req) {
    static const char html[] =
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>chibi-asr CoreP4X</title></head>"
        "<body style='font-family:sans-serif;max-width:40em;margin:2em auto'>"
        "<h1>chibi-asr CoreP4X</h1>"
        "<p><a href='/info'>/info</a> ボードとメモリの状態</p>"
        "<p><a href='/last'>/last</a> 画面に出ている結果 / "
        "<code>/mode?m=full|fast|stream|eco|normal</code> / "
        "<code>/record?ms=5000</code> いまのモードで録音（ボタンと同じく停止後に認識）</p>"
        "<p>認識: <code>curl --data-binary @a.wav 'http://IP/recognize?kind=full'</code>"
        "（kind = full / ctc / stream、16 kHz モノラル 16 bit WAV）</p>"
        "</body></html>";
    httpd_resp_set_type(req, "text/html; charset=utf-8");
    return httpd_resp_send(req, html, sizeof(html) - 1);
}

static std::string info_line() {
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

esp_err_t h_info(httpd_req_t *req) {
    const std::string s = info_line() + "\n";
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, s.data(), s.size());
}

esp_err_t send_text(httpd_req_t *req, const std::string &s) {
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, s.data(), s.size());
}

esp_err_t h_mode(httpd_req_t *req) {
    auto &st = app_state();
    const std::string m = query_str(req, "m", "");
    if (m == "full") apply_mode(MODE_FULL);
    else if (m == "fast") apply_mode(MODE_FAST);
    else if (m == "stream") apply_mode(MODE_STREAM);
    else if (m == "eco") apply_low_memory(true);
    else if (m == "normal") apply_low_memory(false);
    else return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "m = full|fast|stream|eco|normal");
    char buf[96];
    std::snprintf(buf, sizeof(buf), "@OK mode=%s lowmem=%d\n", mode_label(st.mode), st.low_mem ? 1 : 0);
    return send_text(req, buf);
}

// Records `ms` in the current mode, its live recognition included, as the button does, and returns the recording;
// X-Samples short of X-Wall-Ms * 16 is audio the capture dropped
esp_err_t h_record(httpd_req_t *req) {
    auto &st = app_state();
    const int ms = std::max(200, std::min(query_int(req, "ms", 5000), (REC_MAX_SECONDS - 1) * 1000));
    if (!start_recording()) return send_conflict(req, "busy");
    const int64_t t0 = chibi_asr::now_us();
    vTaskDelay(pdMS_TO_TICKS(ms));
    const int n = stop_recording(st.mode);
    const double wall_ms = (chibi_asr::now_us() - t0) / 1000.0;
    char hs[24], hw[24];
    std::snprintf(hs, sizeof(hs), "%d", n);
    std::snprintf(hw, sizeof(hw), "%.0f", wall_ms);
    httpd_resp_set_hdr(req, "X-Samples", hs);
    httpd_resp_set_hdr(req, "X-Wall-Ms", hw);
    return send_wav(req, rec_buffer(), n, 1, "record.wav");
}

esp_err_t h_last(httpd_req_t *req) {
    auto &st = app_state();
    std::string s;
    {
        std::lock_guard<std::mutex> lk(st.ui_mtx);
        s = "status\t" + st.status + "\ntext\t" + st.text + "\nkana\t" + st.kana + "\nheadline\t" + st.headline +
            "\ndetail\t" + st.detail + "\n";
    }
    s += std::string("busy\t") + (st.busy ? "1" : "0") + "\n";
    return send_text(req, s);
}

// Body: 16 kHz mono 16-bit WAV, or bare little-endian samples
esp_err_t h_recognize(httpd_req_t *req) {
    auto &st = app_state();
    const std::string kind = query_str(req, "kind", "full");
    if (kind != "full" && kind != "ctc" && kind != "stream")
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "kind must be full, ctc or stream");
    const size_t len = req->content_len;
    if (len < 2 || len > (size_t)REC_MAX_SECONDS * REC_RATE * 2 + 4096)
        return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "body size");
    std::vector<uint8_t> body(len);
    for (size_t got = 0; got < len;) {
        const int r = httpd_req_recv(req, reinterpret_cast<char *>(body.data()) + got, len - got);
        if (r == HTTPD_SOCK_ERR_TIMEOUT) continue;
        if (r <= 0) return ESP_FAIL;
        got += (size_t)r;
    }
    size_t off = 0, n_bytes = len;
    if (len >= 12 && std::memcmp(body.data(), "RIFF", 4) == 0 && std::memcmp(body.data() + 8, "WAVE", 4) == 0) {
        bool fmt_ok = false;
        n_bytes = 0;
        for (size_t p = 12; p + 8 <= len;) {
            uint32_t sz;
            std::memcpy(&sz, body.data() + p + 4, 4);
            if (std::memcmp(body.data() + p, "fmt ", 4) == 0 && sz >= 16 && p + 8 + 16 <= len) {
                uint16_t fmt, ch, bits;
                uint32_t rate;
                std::memcpy(&fmt, body.data() + p + 8, 2);
                std::memcpy(&ch, body.data() + p + 10, 2);
                std::memcpy(&rate, body.data() + p + 12, 4);
                std::memcpy(&bits, body.data() + p + 22, 2);
                fmt_ok = fmt == 1 && ch == 1 && rate == (uint32_t)REC_RATE && bits == 16;
            } else if (std::memcmp(body.data() + p, "data", 4) == 0) {
                off = p + 8;
                n_bytes = std::min<size_t>(sz, len - off);
                break;
            }
            p += 8 + sz + (sz & 1);
        }
        if (!fmt_ok || n_bytes == 0)
            return httpd_resp_send_err(req, HTTPD_400_BAD_REQUEST, "need a 16 kHz mono 16-bit PCM WAV");
    }
    if (st.recording || st.busy || !st.model_ok) return send_conflict(req, "busy");

    JobReply reply;
    reply.done = xSemaphoreCreateBinary();
    auto *job = new AsrJob();
    job->pcm.resize(n_bytes / 2);
    std::memcpy(job->pcm.data(), body.data() + off, job->pcm.size() * 2);
    body = std::vector<uint8_t>();
    job->mode = kind == "ctc" ? MODE_FAST : MODE_FULL;
    job->stream_only = kind == "stream";
    job->reply = &reply;
    st.busy = true;
    xQueueSend(st.job_queue, &job, portMAX_DELAY);
    xSemaphoreTake(reply.done, portMAX_DELAY);
    vSemaphoreDelete(reply.done);
    httpd_resp_set_type(req, "text/plain; charset=utf-8");
    return httpd_resp_send(req, reply.body.data(), reply.body.size());
}

void start_http() {
    httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
    cfg.stack_size = 6144;
    cfg.core_id = 1;
    cfg.max_uri_handlers = 12;
    cfg.recv_wait_timeout = 30;
    cfg.send_wait_timeout = 30;
    httpd_handle_t srv = nullptr;
    ESP_ERROR_CHECK(httpd_start(&srv, &cfg));
    const httpd_uri_t uris[] = {
        {"/", HTTP_GET, h_index, nullptr},
        {"/info", HTTP_GET, h_info, nullptr},
        {"/recognize", HTTP_POST, h_recognize, nullptr},
        {"/mode", HTTP_GET, h_mode, nullptr},
        {"/record", HTTP_GET, h_record, nullptr},
        {"/last", HTTP_GET, h_last, nullptr},
    };
    for (const auto &u : uris) ESP_ERROR_CHECK(httpd_register_uri_handler(srv, &u));
}

}  // namespace

std::string net_ip() {
    std::lock_guard<std::mutex> lk(g_ip_mtx);
    return g_ip;
}

void net_begin() {
    // M5IOE1 PYG12 enables the L3B rail that feeds the Ethernet PHY (and IR, microSD); M5Unified leaves it alone
    auto &ioe = M5.getIOExpander(0);
    ioe.setHighImpedance(m5::M5IOE1_Class::gpio12, false);
    ioe.setDirection(m5::M5IOE1_Class::gpio12, true);
    ioe.digitalWrite(m5::M5IOE1_Class::gpio12, true);

    // RESET_N is pulled down on the board; the PHY outputs the RMII clock only after it is released
    gpio_config_t io = {};
    io.pin_bit_mask = 1ULL << PIN_PHY_RST;
    io.mode = GPIO_MODE_OUTPUT;
    ESP_ERROR_CHECK(gpio_config(&io));
    gpio_set_level((gpio_num_t)PIN_PHY_RST, 0);
    vTaskDelay(pdMS_TO_TICKS(10));
    gpio_set_level((gpio_num_t)PIN_PHY_RST, 1);
    vTaskDelay(pdMS_TO_TICKS(50));

    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_config_t ncfg = ESP_NETIF_DEFAULT_ETH();
    esp_netif_t *netif = esp_netif_new(&ncfg);

    eth_mac_config_t mac_cfg = ETH_MAC_DEFAULT_CONFIG();
    eth_esp32_emac_config_t emac = ETH_ESP32_EMAC_DEFAULT_CONFIG();
    emac.smi_gpio.mdc_num = PIN_MDC;
    emac.smi_gpio.mdio_num = PIN_MDIO;
    emac.clock_config.rmii.clock_mode = EMAC_CLK_EXT_IN;
    emac.clock_config.rmii.clock_gpio = (emac_rmii_clock_gpio_t)PIN_REF_CLK;
    emac.emac_dataif_gpio.rmii.tx_en_num = PIN_TX_EN;
    emac.emac_dataif_gpio.rmii.txd0_num = PIN_TXD0;
    emac.emac_dataif_gpio.rmii.txd1_num = PIN_TXD1;
    emac.emac_dataif_gpio.rmii.crs_dv_num = PIN_CRS_DV;
    emac.emac_dataif_gpio.rmii.rxd0_num = PIN_RXD0;
    emac.emac_dataif_gpio.rmii.rxd1_num = PIN_RXD1;
    esp_eth_mac_t *mac = esp_eth_mac_new_esp32(&emac, &mac_cfg);

    eth_phy_config_t phy_cfg = ETH_PHY_DEFAULT_CONFIG();
    phy_cfg.phy_addr = ESP_ETH_PHY_ADDR_AUTO;
    phy_cfg.reset_gpio_num = -1;  // released above
    esp_eth_phy_t *phy = esp_eth_phy_new_ip101(&phy_cfg);

    esp_eth_config_t cfg = ETH_DEFAULT_CONFIG(mac, phy);
    esp_eth_handle_t eth = nullptr;
    if (!mac || !phy || esp_eth_driver_install(&cfg, &eth) != ESP_OK) {
        ESP_LOGE(TAG, "Ethernet driver install failed");
        set_status("LAN: 初期化失敗");
        return;
    }
    ESP_ERROR_CHECK(esp_netif_attach(netif, esp_eth_new_netif_glue(eth)));
    ESP_ERROR_CHECK(esp_event_handler_register(ETH_EVENT, ESP_EVENT_ANY_ID, on_eth_event, nullptr));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_ETH_GOT_IP, on_got_ip, nullptr));
    ESP_ERROR_CHECK(esp_eth_start(eth));
    start_http();
}

}  // namespace corep4x

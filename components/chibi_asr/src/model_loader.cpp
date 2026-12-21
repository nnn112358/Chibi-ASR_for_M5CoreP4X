// Author: @nnn112358 (https://github.com/nnn112358)
// Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
// SPDX-License-Identifier: Apache-2.0
#include "chibi_asr/chibi_asr.h"
#include "chibi_asr/kernels.h"

#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef ESP_PLATFORM
#include <esp_log.h>
#include <esp_partition.h>
#include <miniz.h>
#else
#include <fstream>
#include <zlib.h>
#endif

namespace chibi_asr {

uint32_t crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

ModelBuffer::~ModelBuffer() {
    if (data) free_aligned(data);
}

ModelBuffer &ModelBuffer::operator=(ModelBuffer &&o) noexcept {
    if (this != &o) {
        if (data) free_aligned(data);
        data = o.data;
        size = o.size;
        o.data = nullptr;
        o.size = 0;
    }
    return *this;
}

#ifndef ESP_PLATFORM

ModelBuffer load_model_file(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open model.bin: " + path);
    OuterHeader hdr{};
    f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!f || hdr.magic != OUTER_MAGIC) throw std::runtime_error("invalid model.bin outer header: " + path);

    std::vector<uint8_t> comp(hdr.compressed_size);
    f.read(reinterpret_cast<char *>(comp.data()), comp.size());
    if (!f) throw std::runtime_error("failed reading model.bin payload: " + path);

    ModelBuffer out;
    out.size = hdr.uncompressed_size;
    out.data = static_cast<uint8_t *>(alloc_aligned(out.size, false));
    if (!out.data) throw std::bad_alloc();

    if (hdr.flags & FLAG_ZLIB) {
        uLongf dst_len = hdr.uncompressed_size;
        int rc = uncompress(out.data, &dst_len, comp.data(), comp.size());
        if (rc != Z_OK || dst_len != hdr.uncompressed_size)
            throw std::runtime_error("zlib decompress failed (rc=" + std::to_string(rc) + ")");
    } else {
        if (hdr.compressed_size != hdr.uncompressed_size)
            throw std::runtime_error("uncompressed model.bin size mismatch");
        std::memcpy(out.data, comp.data(), out.size);
    }

    uint32_t crc = crc32_ieee(out.data, out.size);
    if (crc != hdr.payload_crc32)
        throw std::runtime_error("model.bin CRC32 mismatch");
    return out;
}

#else

static const char *TAG = "chibi_asr_load";

ModelBuffer load_model_file(const std::string &) {
    throw std::runtime_error("use load_model_partition() on ESP32");
}

ModelBuffer load_model_partition(const char *label) {
    const esp_partition_t *part = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, label);
    if (!part) throw std::runtime_error(std::string("partition not found: ") + label);

    OuterHeader hdr{};
    if (esp_partition_read(part, 0, &hdr, sizeof(hdr)) != ESP_OK)
        throw std::runtime_error("failed reading model partition header");
    if (hdr.magic != OUTER_MAGIC)
        throw std::runtime_error("invalid model partition magic (model.bin not flashed?)");
    if (sizeof(hdr) + hdr.compressed_size > part->size)
        throw std::runtime_error("model.bin exceeds partition size");

    ESP_LOGI(TAG, "Decompressing model: %u B -> %u B (flags=%u)...",
             (unsigned)hdr.compressed_size, (unsigned)hdr.uncompressed_size, (unsigned)hdr.flags);
    int64_t t0 = now_us();

    ModelBuffer out;
    out.size = hdr.uncompressed_size;
    out.data = static_cast<uint8_t *>(alloc_aligned(out.size, false));
    if (!out.data) throw std::runtime_error("PSRAM allocation failed for model");

    if (!(hdr.flags & FLAG_ZLIB)) {
        if (esp_partition_read(part, sizeof(hdr), out.data, out.size) != ESP_OK)
            throw std::runtime_error("failed reading raw model");
    } else {
        auto *decomp = static_cast<tinfl_decompressor *>(alloc_aligned(sizeof(tinfl_decompressor), false));
        constexpr size_t IN_BUF_SIZE = 32 * 1024;
        auto *in_buf = static_cast<uint8_t *>(alloc_aligned(IN_BUF_SIZE, true));
        if (!decomp || !in_buf) {
            if (decomp) free_aligned(decomp);
            if (in_buf) free_aligned(in_buf);
            throw std::runtime_error("failed allocating decompressor buffers");
        }
        tinfl_init(decomp);

        size_t flash_off = sizeof(hdr);
        size_t comp_rem = hdr.compressed_size;
        size_t in_pos = 0, in_avail = 0;
        size_t out_pos = 0;

        while (true) {
            if (in_avail == 0 && comp_rem > 0) {
                size_t to_read = comp_rem < IN_BUF_SIZE ? comp_rem : IN_BUF_SIZE;
                if (esp_partition_read(part, flash_off, in_buf, to_read) != ESP_OK) {
                    free_aligned(decomp);
                    free_aligned(in_buf);
                    throw std::runtime_error("flash read failed");
                }
                flash_off += to_read;
                comp_rem -= to_read;
                in_pos = 0;
                in_avail = to_read;
            }
            size_t in_bytes = in_avail;
            size_t out_bytes = out.size - out_pos;
            uint32_t flags = TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF |
                             (comp_rem > 0 ? TINFL_FLAG_HAS_MORE_INPUT : 0);
            tinfl_status status = tinfl_decompress(decomp, in_buf + in_pos, &in_bytes,
                                                   out.data, out.data + out_pos, &out_bytes, flags);
            in_pos += in_bytes;
            in_avail -= in_bytes;
            out_pos += out_bytes;
            if (status == TINFL_STATUS_DONE) break;
            if (status < 0) {
                free_aligned(decomp);
                free_aligned(in_buf);
                throw std::runtime_error("tinfl_decompress error: " + std::to_string((int)status));
            }
            if (status == TINFL_STATUS_NEEDS_MORE_INPUT && in_avail == 0 && comp_rem == 0) {
                free_aligned(decomp);
                free_aligned(in_buf);
                throw std::runtime_error("tinfl_decompress truncated stream");
            }
        }
        free_aligned(decomp);
        free_aligned(in_buf);
        if (out_pos != out.size)
            throw std::runtime_error("decompressed size mismatch");
    }

    int64_t t1 = now_us();
    uint32_t crc = crc32_ieee(out.data, out.size);
    int64_t t2 = now_us();
    if (crc != hdr.payload_crc32)
        throw std::runtime_error("model CRC32 mismatch");

    ESP_LOGI(TAG, "Model loaded in %.1f ms (decompress %.1f ms, crc %.1f ms)",
             (t2 - t0) / 1000.0, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    return out;
}

#endif

}  // namespace chibi_asr

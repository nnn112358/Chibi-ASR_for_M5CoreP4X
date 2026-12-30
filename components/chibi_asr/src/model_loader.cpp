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

namespace {

void restore_fp16_plane_range(uint8_t *base, size_t total_size, uint32_t offset, uint32_t count) {
    if (count == 0) return;
    if (offset > total_size || count > (total_size - offset) / 4u)
        throw std::runtime_error("model.bin FP16 plane range out of bounds");
    uint8_t *p = base + offset;
    uint8_t *tmp = p + (size_t)2u * count;
    for (uint32_t i = 0; i < count; i++) {
        tmp[(size_t)2u * i] = p[i];
        tmp[(size_t)2u * i + 1u] = p[i + count];
    }
    auto *dst = reinterpret_cast<float *>(p);
    for (uint32_t i = 0; i < count; i++) {
        uint16_t h = (uint16_t)tmp[(size_t)2u * i] | ((uint16_t)tmp[(size_t)2u * i + 1u] << 8);
        dst[i] = fp16_to_f32(h);
    }
}

void restore_fp16_planes(uint8_t *base, size_t total_size) {
    if (total_size < sizeof(InnerHeader)) throw std::runtime_error("model.bin too small for CHAS header");
    const auto *hdr = reinterpret_cast<const InnerHeader *>(base);
    if (hdr->magic != INNER_MAGIC || hdr->version != FORMAT_VERSION)
        throw std::runtime_error("invalid CHAS header for FP16 restore");
    if (hdr->toc_offset > total_size ||
        hdr->num_tensors > (total_size - hdr->toc_offset) / sizeof(TensorRecord))
        throw std::runtime_error("invalid CHAS TOC for FP16 restore");
    const auto *toc = reinterpret_cast<const TensorRecord *>(base + hdr->toc_offset);
    for (uint32_t i = 0; i < hdr->num_tensors; i++) {
        const auto &r = toc[i];
        if (r.dtype == DTYPE_F32) {
            restore_fp16_plane_range(base, total_size, r.data_offset, r.rows * r.cols);
        } else if (r.dtype == DTYPE_Q4_PACKED && r.reserved == r.cols_pad && r.scale_offset != 0) {
            restore_fp16_plane_range(base, total_size, r.scale_offset, r.rows_pad * 2u);
        } else if (r.dtype == DTYPE_Q8_PACKED && r.scale_offset != 0) {
            restore_fp16_plane_range(base, total_size, r.scale_offset, r.rows_pad);
        }
    }
}

}  // namespace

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
    if (hdr.flags & FLAG_FP16_PLANES) restore_fp16_planes(out.data, out.size);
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
    if (hdr.flags & FLAG_FP16_PLANES) restore_fp16_planes(out.data, out.size);

    ESP_LOGI(TAG, "Model loaded in %.1f ms (decompress %.1f ms, crc %.1f ms)",
             (t2 - t0) / 1000.0, (t1 - t0) / 1000.0, (t2 - t1) / 1000.0);
    return out;
}

#endif

}  // namespace chibi_asr

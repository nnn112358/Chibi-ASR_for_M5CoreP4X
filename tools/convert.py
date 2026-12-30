# Author: @nnn112358 (https://github.com/nnn112358)
# Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
# SPDX-License-Identifier: Apache-2.0
"""公式 chibi-asr fp32 重み (model.safetensors + config.json) → CoreP4X / ホスト共用 model.bin 変換器。

  uv run --no-project --with numpy python3 tools/convert.py \
      --weights weights --quant q4_row --out model.bin

フォーマット:
  外側コンテナ (32B):
    magic="CHB1" (4B), flags (4B: 1=zlib), uncompressed_size (4B), compressed_size (4B),
    payload_crc32 (4B), reserved[3] (12B)
    + zlib 圧縮ペイロード

  内側ペイロード (先頭 16B アライン):
    Header (64B):
      magic="CHAS" (4B), version=1 (4B), num_tensors (4B), toc_offset (4B),
      config_offset (4B), config_size (4B), total_size (4B), reserved[9] (36B)
    Tensor TOC (num_tensors × 96B):
      name[64], dtype (0=F32, 1=Q8_PACKED, 4=Q4_PACKED),
      rows, cols, rows_pad, cols_pad, data_offset, scale_offset, reserved (= Q4 group_size)
    Data (各エントリ 16B アライン):
      - F32:       float32[rows * cols]
      - Q8_PACKED: int8[rows_pad/16, cols_pad, 16] + scale float32[rows_pad]
      - Q4_PACKED:
          per-row (reserved == cols_pad): uint8[rows_pad/16, cols_pad/2, 16] + fp32[2, rows_pad] (scale, min)
          group   (reserved == 32/64/128): uint8[rows_pad/16, cols_pad/G, G/2, 16] + fp16[rows_pad/16, cols_pad/G, 2, 16]
    config.tsv (key\tval... UTF-8)

特殊整形:
  - blocks.*.conv.depthwise.weight [C, 1, K] -> [C, K] F32
  - subsample.conv1.weight [128, 1, 3, 3]    -> [128, 9] F32 (kh, kw 順)
  - subsample.conv2.weight [128, 128, 3, 3]  -> [128, 1152] (kh, kw, in_c 順へ転置して im2col を連続コピー化)
  - subsample.out.weight   [256, 2432]       -> [256, 128, 19] → [256, 19, 128] → [256, 2432] (f-major 出力と転置ゼロ整合)
"""
import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np

OUTER_MAGIC = 0x31424843  # "CHB1"
INNER_MAGIC = 0x53414843  # "CHAS"
FORMAT_VERSION = 1

DTYPE_F32 = 0
DTYPE_Q8_PACKED = 1
DTYPE_Q4_PACKED = 4

FLAG_ZLIB = 1
FLAG_FP16_PLANES = 2

# 小さなテンソル・畳み込み・かな CTC ヘッドは F32 保持
F32_TENSORS = {
    "subsample.conv1.weight",
    "head.weight",
}


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    header_len, = struct.unpack_from("<Q", data, 0)
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    base = 8 + header_len
    out = {}
    dtype_map = {"F32": np.float32, "F16": np.float16}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt = dtype_map.get(info["dtype"])
        if dt is None:
            raise ValueError(f"{path}: unsupported dtype {info['dtype']} for {name}")
        start, end = info["data_offsets"]
        arr = np.frombuffer(data, dtype=dt, offset=base + start, count=(end - start) // np.dtype(dt).itemsize)
        out[name] = np.array(arr.reshape(info["shape"]), dtype=np.float32)
    return out


def align16(n: int) -> int:
    return (n + 15) & ~15


def pack_q8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    assert w.ndim == 2
    n, k = w.shape
    max_abs = np.max(np.abs(w), axis=1)
    scale = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale[:, None]), -127, 127).astype(np.int8)
    n_pad, k_pad = align16(n), align16(k)
    qp = np.zeros((n_pad, k_pad), dtype=np.int8)
    qp[:n, :k] = q
    packed = np.ascontiguousarray(qp.reshape(n_pad // 16, 16, k_pad).transpose(0, 2, 1))
    sp = np.zeros(n_pad, dtype=np.float32)
    sp[:n] = scale
    return packed, sp, n_pad, k_pad


def pack_q4_1(w: np.ndarray, group_size: int = 0, use_als: bool = True) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """2D float32 [N, K] → Q4_1 packed uint8 + scale/min
    - group_size == 0 (per-row): group_size = K_pad, scale/min は float32[2, N_pad] (scale, min)
    - group_size in (32, 64, 128): scale/min は uint16(fp16)[N_pad/16, K_pad/G, 2, 16]
    """
    assert w.ndim == 2 and group_size in (0, 32, 64, 128)
    n, k = w.shape
    n_pad = align16(n)
    if group_size == 0:
        k_pad = align16(k)
        eff_g = k_pad
        wf = w.astype(np.float32, copy=False)
        mn = np.min(wf, axis=1)
        mx = np.max(wf, axis=1)
        sc = np.where(mx > mn, (mx - mn) / 15.0, 0.0).astype(np.float32)
        mn = mn.astype(np.float32)
        safe_sc = np.where(sc > 0.0, sc, 1.0)
        q_init = np.where(
            sc[:, None] > 0.0,
            np.clip(np.rint((wf - mn[:, None]) / safe_sc[:, None]), 0, 15),
            0,
        ).astype(np.float32)

        if use_als:
            # 15 iterations of per-row alternating least squares to minimize L2 quantization error
            q_best = q_init
            sc_best = sc.copy()
            mn_best = mn.copy()
            err_best = np.sum((wf - (mn_best[:, None] + sc_best[:, None] * q_best)) ** 2, axis=1)
            q_cur = q_init
            sc_cur = sc.copy()
            mn_cur = mn.copy()
            for _ in range(15):
                q_mean = np.mean(q_cur, axis=1, keepdims=True)
                w_mean = np.mean(wf, axis=1, keepdims=True)
                dq = q_cur - q_mean
                denom = np.sum(dq * dq, axis=1)
                num = np.sum(dq * (wf - w_mean), axis=1)
                valid = denom > 1e-12
                sc_new = np.where(valid, num / np.where(valid, denom, 1.0), 0.0).astype(np.float32)
                sc_new = np.maximum(sc_new, 0.0)
                mn_new = (w_mean[:, 0] - sc_new * q_mean[:, 0]).astype(np.float32)
                safe_new = np.where(sc_new > 0.0, sc_new, 1.0)
                q_cur = np.where(
                    sc_new[:, None] > 0.0,
                    np.clip(np.rint((wf - mn_new[:, None]) / safe_new[:, None]), 0, 15),
                    0.0,
                ).astype(np.float32)
                sc_cur, mn_cur = sc_new, mn_new
            err_als = np.sum((wf - (mn_cur[:, None] + sc_cur[:, None] * q_cur)) ** 2, axis=1)
            better = err_als < err_best
            q_row = np.where(better[:, None], q_cur, q_best).astype(np.uint8)
            sc_row = np.where(better, sc_cur, sc_best).astype(np.float32)
            mn_row = np.where(better, mn_cur, mn_best).astype(np.float32)
        else:
            q_row = q_init.astype(np.uint8)
            sc_row = sc
            mn_row = mn

        q = np.zeros((n_pad, k_pad), dtype=np.uint8)
        q[:n, :k] = q_row
        sc_pad = np.zeros(n_pad, dtype=np.float32)
        mn_pad = np.zeros(n_pad, dtype=np.float32)
        sc_pad[:n] = sc_row
        mn_pad[:n] = mn_row
        q4 = q.reshape(n_pad // 16, 16, k_pad // 2, 2)
        packed = np.ascontiguousarray((q4[..., 0] | (q4[..., 1] << 4)).transpose(0, 2, 1))
        sm = np.ascontiguousarray(np.concatenate([sc_pad, mn_pad])).astype(np.float32)
        return packed, sm, n_pad, k_pad, eff_g

    k_pad = ((k + group_size - 1) // group_size) * group_size
    n_groups = k_pad // group_size
    wp = np.zeros((n_pad, k_pad), dtype=np.float32)
    wp[:n, :k] = w

    wb = wp.reshape(n_pad, n_groups, group_size)
    mn_f16 = np.min(wb, axis=2).astype(np.float16)
    mx = np.max(wb, axis=2)
    sc_f16 = np.where(mx > mn_f16, (mx - mn_f16) / 15.0, 0.0).astype(np.float16)

    mn_f32 = mn_f16.astype(np.float32)
    sc_f32 = sc_f16.astype(np.float32)
    safe_sc = np.where(sc_f32 > 0.0, sc_f32, 1.0)
    q = np.where(
        sc_f32[..., None] > 0.0,
        np.clip(np.rint((wb - mn_f32[..., None]) / safe_sc[..., None]), 0, 15),
        0,
    ).astype(np.uint8)

    q5 = q.reshape(n_pad // 16, 16, n_groups, group_size // 2, 2)
    packed = np.ascontiguousarray((q5[..., 0] | (q5[..., 1] << 4)).transpose(0, 2, 3, 1))

    sc_blk = sc_f16.reshape(n_pad // 16, 16, n_groups).transpose(0, 2, 1)
    mn_blk = mn_f16.reshape(n_pad // 16, 16, n_groups).transpose(0, 2, 1)
    sm = np.ascontiguousarray(np.stack([sc_blk, mn_blk], axis=2)).view(np.uint16)
    return packed, sm, n_pad, k_pad, group_size


def make_config_tsv(cfg: dict) -> bytes:
    au = cfg["audio"]
    net = cfg["network"]
    st = cfg["stream"]
    dec = cfg["decoding"]
    items = [
        ("name", cfg["name"]),
        ("version", cfg["version"]),
        ("sample_rate", au["sample_rate"]),
        ("n_fft", au["n_fft"]),
        ("hop", au["hop"]),
        ("window", au["window"]),
        ("n_mels", au["n_mels"]),
        ("f_min", au["f_min"]),
        ("f_max", au["f_max"]),
        ("log_floor", au["log_floor"]),
        ("d", net["d"]),
        ("heads", net["heads"]),
        ("ff", net["ff"]),
        ("kernel", net["kernel"]),
        ("subsample_channels", net["subsample_channels"]),
        ("encoder_layers", net["encoder_layers"]),
        ("decoder_layers", net["decoder_layers"]),
        ("rope_base", net["rope_base"]),
        ("norm_eps", net["norm_eps"]),
        ("stream_chunk", st["chunk"]),
        ("stream_left", st["left"]),
        ("pad", dec["pad"]),
        ("beam", dec["beam"]),
        ("length_ratio", dec["length_ratio"]),
        ("min_length", dec["min_length"]),
        ("ctc_beam", dec["ctc_beam"]),
        ("ctc_top", dec["ctc_top"]),
        ("blank_skip", dec["blank_skip"]),
        ("w_ctc", dec["w_ctc"]),
        ("b_len", dec["b_len"]),
        ("unaligned_ctc", dec["unaligned_ctc"]),
        ("unknown", cfg["unknown"]),
        ("kana_tokens", cfg["kana_tokens"]),
        ("text_tokens", cfg["text_tokens"]),
    ]
    lines = []
    for k, v in items:
        vals = [str(x) for x in (v if isinstance(v, list) else [v])]
        assert not any(set(x) & set("\t\n\r") for x in vals), f"invalid char in {k}"
        lines.append("\t".join([k, *vals]))
    return ("\n".join(lines) + "\n").encode("utf-8")


def encode_fp16_planes(f32_bytes: bytes) -> bytes:
    arr = np.frombuffer(f32_bytes, dtype="<f4")
    assert np.isfinite(arr).all() and (arr.size == 0 or np.max(np.abs(arr)) < 65504.0), "value out of FP16 range"
    q = arr.astype("<f2").view(np.uint8).reshape(arr.size, 2)
    return q.T.copy().tobytes() + bytes(arr.size * 2)


def build_model_bin(weights_dir: Path, out_path: Path, quant_mode: str = "q4_row", compress_level: int = 9,
                    use_als: bool = True, fp16_aux: bool = False, ctc_only: bool = False):
    cfg = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    if cfg.get("model") != "chibi-asr" or cfg.get("format") != 2:
        raise ValueError(f"unexpected config: model={cfg.get('model')} format={cfg.get('format')}")
    if ctc_only:
        cfg["network"]["decoder_layers"] = 0
    weights = read_safetensors(weights_dir / "model.safetensors")
    config_bytes = make_config_tsv(cfg)

    n_mels = cfg["audio"]["n_mels"]
    sub_ch = cfg["network"]["subsample_channels"]
    sub_f = ((n_mels - 3) // 2 + 1 - 3) // 2 + 1  # 19

    entries = []

    def add_2d(name: str, w: np.ndarray):
        assert w.ndim == 2
        if quant_mode == "q8":
            packed, sp, npad, kpad = pack_q8(w)
            entries.append((name, DTYPE_Q8_PACKED, w.shape[0], w.shape[1], npad, kpad, packed.tobytes(), sp.tobytes(), 0))
            return
        if quant_mode == "q4_hybrid" and name in ("decoder.embed.weight", "text_head.weight"):
            packed, sp, npad, kpad = pack_q8(w)
            entries.append((name, DTYPE_Q8_PACKED, w.shape[0], w.shape[1], npad, kpad, packed.tobytes(), sp.tobytes(), 0))
            return
        g = 0 if quant_mode in ("q4_row", "q4_hybrid") else int(quant_mode.split("_g")[1])
        packed, sm, npad, kpad, eff_g = pack_q4_1(w, g, use_als=use_als)
        entries.append((name, DTYPE_Q4_PACKED, w.shape[0], w.shape[1], npad, kpad, packed.tobytes(), sm.tobytes(), eff_g))

    for name in sorted(weights):
        if ctc_only and name.startswith("decoder."):
            continue
        assert len(name.encode("utf-8")) < 64, f"name too long: {name}"
        arr = weights[name]
        if arr.ndim == 1:
            w = np.ascontiguousarray(arr, dtype=np.float32)
            entries.append((name, DTYPE_F32, w.shape[0], 1, w.shape[0], 1, w.tobytes(), b"", 0))
        elif name.endswith("depthwise.weight"):
            # [C, 1, K] -> [C, K] F32
            w = np.ascontiguousarray(arr.reshape(arr.shape[0], arr.shape[-1]), dtype=np.float32)
            entries.append((name, DTYPE_F32, w.shape[0], w.shape[1], w.shape[0], w.shape[1], w.tobytes(), b"", 0))
        elif name == "subsample.conv1.weight":
            # [128, 1, 3, 3] -> [128, 9] F32
            w = np.ascontiguousarray(arr.reshape(arr.shape[0], -1), dtype=np.float32)
            entries.append((name, DTYPE_F32, w.shape[0], w.shape[1], w.shape[0], w.shape[1], w.tobytes(), b"", 0))
        elif name == "subsample.conv2.weight":
            # [out_c=128, in_c=128, kh=3, kw=3] -> [128, 9*128=1152] (kh, kw, in_c 順)
            w = np.ascontiguousarray(arr.transpose(0, 2, 3, 1).reshape(arr.shape[0], -1), dtype=np.float32)
            add_2d(name, w)
        elif name == "subsample.out.weight":
            # PyTorch: [d, sub_ch * sub_f] (c-major) -> [d, sub_f * sub_ch] (f-major)
            d = arr.shape[0]
            w = np.ascontiguousarray(arr.reshape(d, sub_ch, sub_f).transpose(0, 2, 1).reshape(d, sub_f * sub_ch), dtype=np.float32)
            add_2d(name, w)
        elif name in F32_TENSORS:
            w = np.ascontiguousarray(arr, dtype=np.float32)
            entries.append((name, DTYPE_F32, w.shape[0], w.shape[1], w.shape[0], w.shape[1], w.tobytes(), b"", 0))
        else:
            assert arr.ndim == 2, f"unexpected shape {arr.shape} for {name}"
            add_2d(name, arr)

    header_size = 64
    toc_entry_size = 96
    toc_offset = header_size
    cur = align16(toc_offset + len(entries) * toc_entry_size)

    toc_records = []
    data_chunks = []
    stats = {DTYPE_F32: 0, DTYPE_Q8_PACKED: 0, DTYPE_Q4_PACKED: 0}
    scale_total = 0

    for name, dtype, rows, cols, rpad, cpad, dbytes, sbytes, reserved in entries:
        if fp16_aux:
            if dtype == DTYPE_F32:
                dbytes = encode_fp16_planes(dbytes)
            elif dtype == DTYPE_Q4_PACKED and reserved == cpad and sbytes:
                sbytes = encode_fp16_planes(sbytes)
            elif dtype == DTYPE_Q8_PACKED and sbytes:
                sbytes = encode_fp16_planes(sbytes)
        cur = align16(cur)
        doff = cur
        data_chunks.append((doff, dbytes))
        cur += len(dbytes)
        stats[dtype] += len(dbytes)
        soff = 0
        if sbytes:
            cur = align16(cur)
            soff = cur
            data_chunks.append((soff, sbytes))
            cur += len(sbytes)
            scale_total += len(sbytes)
        toc_records.append((name, dtype, rows, cols, rpad, cpad, doff, soff, reserved))

    cur = align16(cur)
    config_offset = cur
    data_chunks.append((config_offset, config_bytes))
    cur += len(config_bytes)

    total_size = align16(cur)
    payload = bytearray(total_size)

    struct.pack_into(
        "<7I36x", payload, 0,
        INNER_MAGIC, FORMAT_VERSION, len(entries), toc_offset,
        config_offset, len(config_bytes), total_size,
    )
    for i, (name, dtype, rows, cols, rpad, cpad, doff, soff, resv) in enumerate(toc_records):
        nb = name.encode("utf-8")
        struct.pack_into("<64s8I", payload, toc_offset + i * toc_entry_size,
                         nb + b"\0" * (64 - len(nb)), dtype, rows, cols, rpad, cpad, doff, soff, resv)
    for off, chunk in data_chunks:
        payload[off : off + len(chunk)] = chunk

    payload_bytes = bytes(payload)
    crc = zlib.crc32(payload_bytes) & 0xFFFFFFFF
    compressed = zlib.compress(payload_bytes, level=compress_level) if compress_level > 0 else payload_bytes
    flags = (FLAG_ZLIB if compress_level > 0 else 0) | (FLAG_FP16_PLANES if fp16_aux else 0)

    outer_header = struct.pack("<5I12x", OUTER_MAGIC, flags, len(payload_bytes), len(compressed), crc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(outer_header + compressed)

    total_comp = len(outer_header) + len(compressed)
    print(f"量子化モード: {quant_mode} / テンソル数: {len(entries)}")
    print(f"  Q4_PACKED: {stats[DTYPE_Q4_PACKED] / 1e6:.2f} MB")
    print(f"  Q8_PACKED: {stats[DTYPE_Q8_PACKED] / 1e6:.2f} MB")
    print(f"  F32:       {stats[DTYPE_F32] / 1e6:.2f} MB")
    print(f"  scales:    {scale_total / 1e6:.2f} MB")
    print(f"  config:    {len(config_bytes) / 1e3:.1f} KB")
    print(f"展開後合計: {len(payload_bytes) / 1048576:.2f} MiB ({len(payload_bytes)} B)")
    print(f"圧縮後合計: {total_comp / 1048576:.2f} MiB ({total_comp} B, {100.0 * len(compressed) / len(payload_bytes):.1f}%)")
    if total_comp > 0xDF0000:
        print(f"警告: CoreP4X model パーティション上限 ({0xDF0000 / 1048576:.2f} MiB) を超過しています")
    print(f"書き出し: {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "model.bin")
    p.add_argument("--quant", choices=("q4_row", "q4_hybrid", "q4_g128", "q4_g64", "q4_g32", "q8"), default="q4_row")
    p.add_argument("--level", type=int, default=9)
    p.add_argument("--no-als", action="store_true", help="disable ALS refinement for Q4_1 per-row quantization")
    p.add_argument("--fp16-aux", action="store_true", help="store F32 tensors & scales as transposed FP16 planes")
    p.add_argument("--ctc-only", action="store_true", help="drop decoder.* weights for smaller CTC-only model")
    a = p.parse_args()
    build_model_bin(a.weights, a.out, a.quant, a.level, use_als=not a.no_als, fp16_aux=a.fp16_aux, ctc_only=a.ctc_only)


if __name__ == "__main__":
    main()

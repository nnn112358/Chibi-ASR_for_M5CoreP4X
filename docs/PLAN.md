# Chibi-ASR for M5Stack CoreP4X — 設計と実装の記録

計画: 2026-12-21 / 実装結果の反映: 2026-12-22  
対象モデル: [simulacra-inc/chibi-asr](https://github.com/simulacra-inc/chibi-asr) (`chibi-asr-base` v0.1.0, format 2, 27.72M パラメータ)  
参考実装: [Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X)  
対象デバイス: M5Stack CoreP4X（ESP32-P4 rev v3.2, 400 MHz × 2 コア, Flash 16 MB, HEX PSRAM 32 MB @ 200 MHz, 480×480 タッチ液晶, ES7210 マイク / ES8311 スピーカー）  
ツールチェイン: ESP-IDF `v5.5.x` / M5Unified `>=0.3.1` / C++17 + ESP32-P4 PIE SIMD (`xespv`)

1〜8 章は実装前の計画で、見積もりは計画時の値である。実装で変わった点は各所に「実装」として書き添え、実測値は 9 章にまとめる。

---

## 1. 目標と設計原則

1. **完全スタンドアロン動作**: PC・ネットワーク不要で、CoreP4X 内蔵 ES7210 マイクから日本語音声（16 kHz）を取り込み、読み（カタカナ）と表示テキスト（漢字かな交じり）を単体で認識し、480×480 タッチ液晶に表示する。
2. **モデル無改変**: 公式 `simulacra-inc/chibi-asr`（27,722,397 パラメータ）の再学習・層削減を行わず、フル構成（Subsample + 12 層 Conformer Encoder + Kana/Display CTC + 6 層 Attention Decoder）をそのまま収容・推論する。
3. **ストリーミング＋確定リスコアの両対応**
   - 発話中: ストリーミング Encoder（`chunk=16, left=4` = 0.64 秒刻み）によるリアルタイム Display/Kana CTC 表示
   - 発話終了後: 前後 0.5 秒パディング付きフル認識（Encoder + Attention Decoder Beam Search `beam=4` + CTC Prefix Beam `beam=8` + 結合リスコア `dec + 0.7*ctc - 0.5*len`）
4. **PC ホスト版と実機の 100% 共通コア**: `components/chibi_asr/` を PC（`host/`）と ESP32-P4 で完全共用し、PyTorch 参照実装との精度一致検証（Stage 1）および PC vs 実機の一致検証（Stage 3）を自動化する。

> 実装: 認識は本体だけで完結する。LAN（Ethernet）の HTTP は、開発時に音声を送って認識させたり、録音を取り出したりするために加えた（6.3）。

---

## 2. ハードウェア制約と事前メモリ・精度・速度検証結果

公式 `simulacra-inc/chibi-asr`（`model.safetensors` 110.89 MB fp32 + `config.json` 44 KB）を用いた実測検証の結果、Q4_1 per-row（4.0 bit/param）により Flash・PSRAM・内部 SRAM すべてに余裕をもって収まることを確認した。

### 2.1 モデル構成（27,722,397 パラメータ）

| モジュール | パラメータ数 | テンソル数 | fp32 | Q8 | Q4_1 per-row |
|---|---:|---:|---:|---:|---:|
| Encoder Blocks (12 層, `d=256, ff=1024, heads=4, k=15`) | 18,220,032 | 336 | 72.88 MB | 18.22 MB | 9.11 MB |
| Decoder Layers (6 層, `d=256, ff=1024, heads=4`, QK-Norm) | 6,323,712 | 168 | 25.29 MB | 6.32 MB | 3.16 MB |
| `text_head` (Display CTC, `4646 × 256`) | 1,194,022 | 2 | 4.78 MB | 1.19 MB | 0.60 MB |
| `decoder.embed` (共有入出力, `4646 × 256`) | 1,189,376 | 1 | 4.76 MB | 1.19 MB | 0.59 MB |
| `subsample` (Conv2d 3×3 s2 ×2 + Linear `2432→256`) | 771,712 | 6 | 3.09 MB | 0.77 MB | 0.39 MB |
| `head` (Kana CTC, `87 × 256`) + Norm + Fbank | 23,543 | 8 | 0.09 MB | 0.02 MB | 0.09 MB (F32) |
| 合計 | 27,722,397 | 521 | 110.89 MB | 27.72 MB | ~14.6 MiB |

> すべての 2D 線形重みの入出力次元は 16 の倍数（`256, 512, 768, 1024, 2432`、語彙層のみ `4646→4656`, `87→96` パディング）であり、ESP32-P4 PIE 16 列パックと完全整合する。

### 2.2 Flash（16 MB）収容＆量子化精度検証

パーティション構成（計画時は `Chibi-TTS_for_M5CoreP4X` の実績を踏襲）は次のとおり。
- `factory` app: `0x20000` 〜 `0x1D0000`（1.81 MB）
- `model` data: `0x1F0000` 〜 `0xE10000`（14.06 MiB / 14.74 MB）

> 実装: Ethernet と HTTP サーバでアプリが 1.81 MB を超えたため、`factory` を `0x20000` 〜 `0x210000`（1.94 MB）、`model` を `0x210000` 〜 `0x1000000`（13.94 MiB）に変えた。圧縮後のモデル 12.68 MiB は収まり、アプリの残りは 2% である。

公式重みの実パック＋zlib（level 9）圧縮サイズ、および日本語 10 文（`yamato` / `mio` 音声、漢字・数字・疑問文含む）での認識精度の検証結果は次のとおり。

| 量子化方式 | 展開後 (PSRAM) | 圧縮後 (Flash) | 14.06 MiB 収容 | 10 文 CER (vs FP32) | 完全一致 (vs FP32) |
|---|---:|---:|:---:|---:|---:|
| All Q4_1 per-row（採用） | 14.59 MiB | 12.68 MiB (13.30 MB) | OK (+1.38 MiB) | 0.00% | 10/10（W4A8 でも 10/10） |
| All Q4_1 G=128 | 14.78 MiB | 13.43 MiB (14.09 MB) | OK (+0.63 MiB) | 0.00% | 10/10 |
| Q4_row + embed/text_head Q8 | 15.69 MiB | 13.73 MiB (14.40 MB) | OK (+0.33 MiB) | 0.00% | 10/10 |
| All Q4_1 G=64 | 15.60 MiB | 14.54 MiB (15.24 MB) | 超過 (-0.48 MiB) | 0.00% | 9/10 |
| All Q4_1 G=32 | 17.24 MiB | 16.29 MiB (17.09 MB) | 超過 (-2.23 MiB) | — | — |
| All Q8（参考・PC 用） | 27.40 MiB | 25.18 MiB (26.40 MB) | 超過 | 0.00% | 10/10 |

- **選定理由**: `All Q4_1 per-row`（1D / Depthwise Conv / `subsample.conv1` / `head` のみ F32 保持）は Flash 余裕最大（1.38 MiB）、PSRAM 最小（14.59 MiB）、W4A8 精度劣化 0%、さらに最速の融合 PIE カーネル `pie_gemm_q4_row_mf` を全層で使用可能。変換ツールは `--quant q4_row | q4_hybrid | q8` を透過サポートし、PC 比較にも流用する。

### 2.3 PSRAM（32 MB HEX）収容＆省メモリ設計

- **待機時ベース消費**: M5GFX 等 約 2.86 MiB ＋ 展開後モデル 14.59 MiB ＝ 約 17.5 MiB
- **推論・録音に使える空き PSRAM**: 約 14.5 MiB

素朴実装で超過する 3 箇所を以下の通り省メモリ化する。

1. **Subsample Conv2d の時間方向タイル化**
   - `conv1` 出力 `[128, T/2, 39]` を全時刻一括確保すると 10 秒で 13.0 MiB / 30 秒で 36.7 MiB。
   - **対策**: 64 mel フレーム（出力 16 encoder フレーム相当、重なり 3 フレーム考慮）単位でタイル実行し、中間バッファを 0.76 MiB 固定 に抑制。
2. **Display CTC `text_head`（`V=4646`）のチャンク逐次処理**
   - `[T_enc, 4646]` fp32 を全フレーム保持すると 10 秒で 4.8 MiB / 30 秒で 13.7 MiB。
   - **対策**: 16 フレーム単位で `text_head` → `log_softmax` を計算しながら `ctc_greedy` と `prefix_beam` を逐次更新。リスコア用の `ctc_scores` は (a) 確定した候補集合（最大 ~13 件、ユニークトークン数十個）に対して `text_head` の該当行のみ再計算するか、(b) `prefix_beam` の top-K ログ確率＋候補トークン用再計算で < 0.5 MiB に抑える（`T_enc * unique_tokens <= 750 * 80 = 240 KB`）。
3. **Attention Decoder KV キャッシュの int8 量子化**
   - 6 層 Cross-KV（`6 × 2 × T_enc × 256`）と beam=4 Self-KV（`6 × 4 × 2 × U_max × 256`）を fp32 で持つと 10 秒で 8.3 MiB / 30 秒で 23.5 MiB。
   - **対策**: 各ヘッド（`dh=64`）を QK-Norm 適用後（Self は RoPE 後）に per-head int8 + fp32 scale で格納し、メモリを 1/4（10 秒 2.1 MiB / 30 秒 6.0 MiB）に削減。PIE 内積とも直接親和性が高い。

| 発話長 | Encoder フレーム `T'` | 素朴ワーク PSRAM | 対策後ワーク PSRAM | 推定空き PSRAM 残 |
|---:|---:|---:|---:|---:|
| 3 秒 | 98 | 4.9 MiB | ~1.5 MiB | ~13.0 MiB |
| 5 秒 | 148 | 7.5 MiB | ~2.0 MiB | ~12.5 MiB |
| 10 秒 | 273 | 13.8 MiB | ~3.5 MiB | ~11.0 MiB |
| 15 秒 | 398 | 20.1 MiB | ~4.5 MiB | ~10.0 MiB |
| 30 秒 | 773 | 38.9 MiB (OOM) | ~7.5 MiB | ~7.0 MiB |
| ストリーミング（無制限長） | 窓最大 80 | — | < 2.0 MiB (定数) | ~12.5 MiB |

### 2.4 内部 SRAM（768 KB, 内 L2 256 KB）および演算量見積もり

> 実測では FULL の RTF は 1.07 で、下表の見積もり 0.35〜0.56 に届かなかった（9 章）。エンコーダは演算律速（実効約 3.5 GMAC/s）、デコーダは 1 ステップ約 75 ms で、時間はほぼ半分ずつである。

- **内部 SRAM**: `d=256, ff=1024` は `Chibi-TTS` の `chibi-yomi` と同一幅。L1 ワーク（`xq_batch[4096]`, `w_s8[4096]`, LUT 群）および 2 コアワーカータスク（20 KiB スタック）構成をそのまま踏襲し、通常時 60 KiB 以上、`ECO` モード時 240 KiB 以上の空きを確保する。
- **演算量と推定実行時間**（CoreP4X 2 コア PIE 実効 2.0〜3.0 GMAC/s 想定）

| 発話長 | 総演算量 (フル認識) | フル認識推定時間 (RTF) | ストリーミング CTC 推定 (RTF) |
|---:|---:|---:|---:|
| 3 秒 | 3.38 GMAC | 1.1〜1.7 秒 (0.38〜0.56) | ~0.9 秒 (0.30) |
| 5 秒 | 5.35 GMAC | 1.8〜2.7 秒 (0.36〜0.54) | ~1.4 秒 (0.27) |
| 10 秒 | 10.53 GMAC | 3.5〜5.3 秒 (0.35〜0.53) | ~2.5 秒 (0.25) |
| 15 秒 | 16.08 GMAC | 5.4〜8.0 秒 (0.36〜0.54) | ~3.6 秒 (0.24) |

---

## 3. プロジェクト・ディレクトリ構成

`chibi-asr` 本体の Python パッケージに影響を与えない独立 ESP-IDF プロジェクトとして `Chibi-ASR_for_M5CoreP4X/` を作成する。

```text
Chibi-ASR_for_M5CoreP4X/
├── CMakeLists.txt                  # ESP-IDF プロジェクト定義 (project(chibi_asr_corep4x))
├── partitions.csv                  # 16 MB Flash (factory 1.94 MB + model 13.94 MiB)
├── sdkconfig.defaults              # ESP32-P4 rev3.2 / 400MHz / HEX PSRAM 200MHz / L2 256KB / Ethernet / -O3
├── README.md                       # 概要・ビルド手順・使い方
├── assets/demo.gif                 # README の動作画像
├── docs/
│   └── PLAN.md                     # 本書
├── components/chibi_asr/           # PC・ESP32-P4 完全共用 C++17 推論エンジン
│   ├── CMakeLists.txt
│   ├── include/chibi_asr/
│   │   ├── chibi_asr.h             # 公開 API (Recognizer / Result / StreamState / Timings / RecognizeOptions)
│   │   ├── model_format.h          # model.bin ヘッダ・TOC・TensorView (Q4_1 / Q8 / F32)
│   │   ├── kernels.h               # PIE / C カーネル・並列実行・メモリ管理
│   │   └── fast_math.h             # 決定論的な log / exp と LUT (SiLU / Sigmoid / GELU / exp)
│   └── src/
│       ├── model_loader.cpp        # Flash パーティション ROM tinfl 展開 + CRC32 / PC ファイル読込
│       ├── runtime.cpp             # アライン確保・ピーク計測・2 コアワーカー・ECO 再配置
│       ├── kernels_pie.S           # ESP32-P4 PIE SIMD (IRAM, q3 不使用, esp.lp.setup 不使用)
│       ├── kernels_ref.cpp         # 純 C リファレンスカーネル + 起動時 PIE 自己テスト
│       ├── matmul_internal.h       # 逆量子化・SiLU 融合などの共通部品
│       ├── matmul_q4.cpp           # Q4_1 (per-row / G=32,64,128) 行列積 + FFN SiLU 融合
│       ├── matmul_q8.cpp           # Q8 行列積 (hybrid / PC 比較用)
│       ├── nn_ops.h / .cpp         # LayerNorm, log_softmax, RoPE テーブル, Linear
│       ├── fbank.h / .cpp          # 16 kHz PCM → 512-pt RFFT → 80-bin HTK Log-Mel + mean/std 正規化
│       ├── subsample.cpp           # タイル化 Subsample Conv2d
│       ├── encoder.h / .cpp        # 12 層 Conformer Encoder（一括・チャンクマスク）
│       ├── encoder_stream.cpp      # 逐次ストリーミング Encoder（過去フレームのキャッシュ）
│       ├── ctc.h / .cpp            # CTC Greedy / Prefix Beam Search / Forward Log-Prob スコアリング
│       ├── decoder.h / .cpp        # 6 層 Attention Decoder のビームサーチとリスコア
│       ├── decoder_cache.cpp       # Cross-KV の事前計算と Self-KV のノードプール (KVPool)
│       ├── recognizer.cpp          # Recognizer 本体 (設定の読込 / recognize)
│       └── recognizer_stream.cpp   # ストリーミング API (stream_create / stream_push / stream_flush)
├── main/                           # CoreP4X アプリ層 (M5Unified)
│   ├── CMakeLists.txt
│   ├── idf_component.yml           # idf >=5.5, m5stack/m5unified >=0.3.1
│   ├── app_state.h                 # 共有状態・動作モード・認識ジョブキュー
│   ├── main.cpp                    # 起動、モデル展開、認識ワーカー、UI タスク
│   ├── live.h / .cpp               # 録音中のライブ字幕 (STREAM: 逐次 Encoder、FULL: 全体の再認識)
│   ├── audio_in.h / .cpp           # M5.Mic (ES7210) 16 kHz 録音・リングバッファ・レベル
│   ├── ui.h / .cpp                 # 480×480 日本語タッチ UI
│   ├── net.h / .cpp                # Ethernet (IP101GRI) と HTTP サーバ
│   ├── serial_proto.h / .cpp       # USB Serial/JTAG の制御コマンド
│   └── bench.h / .cpp              # PIE / Q4_1 / PSRAM マイクロベンチマーク
├── host/                           # PC ホスト版ビルド＆精度検証
│   ├── CMakeLists.txt
│   ├── main.cpp                    # CLI: chibi_asr_host model.bin input.wav [--ctc-only | --stream | --inc-stream]
│   └── verify.py                   # PyTorch 参照 (chibi_asr.load) vs C++ ホスト版 ステージ別・CER 検証
└── tools/
    ├── convert.py                  # model.safetensors + config.json → model.bin (Q4_1 per-row / hybrid / q8)
    ├── net_cmd.py                  # LAN 経由の認識・録音・実機と PC 版の一致確認 (Stage 3)
    └── serial_cmd.py               # USB シリアル経由の制御
```

---

## 4. 推論エンジン設計詳細（`components/chibi_asr/`）

### 4.1 バイナリモデル形式 (`model.bin`)

`Chibi-TTS_for_M5CoreP4X` の `CHB1` コンテナ＋`tinfl` ストリーミング展開＋IEEE CRC32 検証を踏襲する。
- **外側ヘッダ (32 B)**: `magic="CHB1"`, `flags (1=zlib)`, `uncompressed_size`, `compressed_size`, `payload_crc32`
- **内側ヘッダ (64 B)**: `magic="CHAS"`, `version=1`, `num_tensors`, `toc_offset`, `config_offset`, `config_size`, `total_size`
- **設定データ**: `config.json`（`audio`, `network`, `stream`, `decoding`, `kana_tokens[87]`, `text_tokens[4646]`, `unknown` を軽量 TSV 形式で格納し JSON パーサ不要化）
- **テンソル量子化ルール** (`--quant q4_row` デフォルト)
  - `DTYPE_F32`: 1D テンソル全般（LayerNorm `weight/bias`, Linear `bias`, `fbank.mean/std`）、`blocks.*.conv.depthwise.weight` `[256, 15]`、`subsample.conv1.weight` `[128, 9]`、`head.weight` `[87, 256]`
  - `DTYPE_Q4_PACKED` (per-row, `group_size == cols_pad`): `subsample.conv2.weight` (`[128, 1152]` へ転置整形)、`subsample.out.weight` (`[256, 2432]`)、Encoder 12 層の全 Linear、Decoder 6 層の全 Linear、`text_head.weight` (`[4646, 256]`)、`decoder.embed.weight` (`[4646, 256]`)
  - 備考: `decoder.embed.weight` は入力 Embedding ルックアップと出力 Projection (`norm(y) @ embed^T`) で共用するため、Q4_1 パック1本からルックアップ復号も行列積も直接実行可能にする（二重保持しない）。

### 4.2 Stage A: 音響フロントエンド (`fbank.cpp`)

PyTorch 参照（`src/chibi_asr/audio.py`）と数値一致させる。
- 入力: 16 kHz float `[-1, 1]`（マイク int16 を `1/32768.0f` スケーリング）
- 窓関数: 400 サンプル Hann 窓（`torch.hann_window(400)`、periodic: `0.5 * (1 - cos(2*pi*i/400))`）、ホップ 160（10 ms）、ゼロパディング 512 点 RFFT
- パワースペクトル: `re^2 + im^2`（257 bin）× HTK メルフィルタバンク（80 bin, 20 Hz〜8000 Hz, 非正規化三角形）
- `log(mel_power + 1e-6)` → `(x - fbank.mean) / fbank.std`
- 計算量: 1 秒 = 98 フレーム × 512 点 FFT（約 0.5 ms 未満）。float32 Radix-2 FFT で高精度計算する（512 点は極小なので fp32 でも十分高速・高精度）。

### 4.3 Stage B: タイル化 Subsample (`subsample.cpp`)

- `conv1`: `Conv2d(1, 128, k=3, s=2)` + GELU → 周波数方向 `80 → 39`
- `conv2`: `Conv2d(128, 128, k=3, s=2)` + GELU → 周波数方向 `39 → 19`（im2col `[T_tile * 19, 1152]` → Q4_1 PIE GEMM `[128, 1152]` で高速実行）
- `out`: `[T', 128 * 19 = 2432]` → Q4_1 PIE GEMM `[256, 2432]`
- **タイル化**: mel 64 フレーム単位で処理し、チャンク境界は受容野（`conv1` + `conv2` で 7 mel フレーム、ストライド 4）を正確にスライドする。全時刻一括結果とビット一致する。

### 4.4 Stage C: 12 層 Conformer Encoder (`encoder.cpp` / `encoder_stream.cpp`)

各ブロック（`d=256, heads=4, dh=64, ff=1024, k=15`）の厳密な演算順は次のとおり。
1. **FF1 (Macaron)**: `x += 0.5 * down(silu(up(LN(x))))`
   - `up` (`[1024, 256]`) は SiLU LUT 融合＋非対称 int8 量子化（`matmul_q4_row_fused_act_quant` へ `ACT_SILU` 追加）で PSRAM 中間 fp32 を削減。
2. **Self-Attention with RoPE**
   - `qkv = LN(x) @ W_qkv^T + b`（`[T', 768]`）
   - 各ヘッド `dh=64` に対して Half-split RoPE（`x1 = x[:32], x2 = x[32:]`, `base=10000.0`, `freqs = 1 / 10000^(i/32)`）を適用（※`chibi-tts` のインターリーブ RoPE と異なるため注意）
   - チャンクマスク対応 FlashAttention-2 / 単一パス PIE SDPA（`chunk=0` 全域、`chunk=16, left=4` ストリーミング局所窓）
   - `x += out(ctx)`（残差加算融合）
3. **Causal Depthwise ConvModule**
   - `y = GLU(up(LN(x)))`（`[T', 512] → [T', 256]`, `a * sigmoid(b)`）
   - 左パディング `kernel - 1 = 14` の Causal Depthwise Conv1d（`k=15`, fp32, L1 リングバッファ）
   - `x += down(silu(LN2(y)))`
4. **FF2 (Macaron)**: `x += 0.5 * down(silu(up(LN(x))))`
5. 全 12 ブロック後に最終 `encoder.norm`（LayerNorm）を適用。

ストリーミング実行 (`stream` モード)
- 1 チャンク = 16 encoder フレーム（0.64 秒、mel 64 フレーム + 先読み 3 フレーム = 合計 720 サンプル遅延）。
- 各層に Causal Conv 状態（直近 14 フレーム × 256 fp32 = 14 KB × 12 層 = 168 KB）と Attention KV 状態（直近 `left*chunk = 64` フレーム分 int8 = ~32 KB × 12 層 = 384 KB）を保持すれば、チャンク単位の増分推論が PyTorch `rec.stream(samples)` と完全一致する。

> 実装: 逐次と一括のストリーミングは 10/10 で一致した。ストリームの先頭と末尾にも `pad`（0.5 秒）の無音を足す。足さないと、最初のチャンクに過去がなく最後のチャンクに後続の音声がないため、文頭と文末の語が落ちた（PyTorch との CER 9.4% → 2.35%）。

### 4.5 Stage D: CTC ヘッド・Greedy・Prefix Beam・CTC スコア (`ctc.cpp`)

- **Kana CTC**: `head(x)` (`[T', 87]`, F32) → `log_softmax` → `ctc_greedy` → カタカナ文字列
- **Display CTC**: `text_head(x)` (`[T', 4646]`, Q4_1) を 16 フレーム単位で計算し、そのたびに次を行う。
  1. `ctc_greedy` 更新
  2. `prefix_beam` 更新（`beam=8, top=8, blank_skip=0.999`）
  3. 各フレームの `log_sum_exp`（正規化定数 `lse[t]`）と `blank_lp[t]` を保存（`T' * 8 B`）
- **CTC スコアリング (`ctc_scores`)**
  - 候補列挙（Decoder beam 最大 4 + CTC greedy 1 + Prefix beam 最大 8、重複除去で通常 4〜10 候補）に出現する ユニーク非ブランク ID 集合 `U_ids`（通常 20〜80 個）のみを抽出。
  - `text_head` の `U_ids` 行だけを再計算して `lp[t, id] = logit[t, id] - lse[t]` を得る（`U_ids` ≤ 80 行なので計算量 < 2%、メモリ < 250 KB）。
  - 標準 CTC Forward DP（対数領域, blank=0）で `F.ctc_loss(..., reduction="none")` と完全一致する対数確率を計算する（アライン不能時は `-1e9`）。

### 4.6 Stage E: 6 層 KV-Cache Attention Decoder (`decoder.cpp` / `decoder_cache.cpp`)

PyTorch 参照（`DecoderLayer` / `decoder_beam` / `decoder_scores`）に完全準拠する。
- **事前計算（1 回のみ）**
  - 各層 `l = 0..5` で Encoder 出力 `memory [T', 256]` に対し `kv = W_kv(memory) + b` → `cross_k_norm(k)`（`dh=64` LayerNorm）を適用し、Cross-K / Cross-V を int8 + per-head scale でキャッシュ。
- Beam Search (`beam=4`, `limit = max(10, int(T' * 0.4))`)
  - 各ステップ `u` でアクティブビーム（最大 4 本）の最新トークンのみを入力する。
    - `y = embed_lookup_q4(tok)`（`[B, 256]`）
    - 各層 `l`
      1. Self-Attn: `qkv = W_qkv(LN1(y))` → `self_q_norm(q)`, `self_k_norm(k)` → Half-split RoPE at position `u` → Self-KV キャッシュへ追加（int8）→ Causal SDPA → `self_out` + 残差
      2. Cross-Attn: `q = W_q(LN2(y))` → `cross_q_norm(q)` → Cross-KV キャッシュと SDPA → `cross_out` + 残差
      3. FF: `y += down(silu(up(LN(y))))`
    - 最終 `decoder.norm(y)` → `logits = y @ embed^T`（Q4_1 PIE GEMM、`[B, 4646]`）→ `log_softmax`
  - 終了判定・長さ正規化ソート（`score / (len + 1)`）を PyTorch `decoder_beam` と厳密一致させる。
- **候補リスコア (`decoder_scores`)**
  - `beams` 由来の候補はビーム探索中の対数尤度をそのまま再利用可能（検証用オプションで再計算も可）。
  - CTC 由来の追加候補のみ KV キャッシュ（共通プレフィックス共有またはバッチ実行）でデコーダ対数尤度を算出。
  - 最終選択: `argmax_j (decoder_j + 0.7 * ctc_j - 0.5 * len_j)`。

> 実装:
> - Self-KV は位置ごとのノード（`KVPool`）に持ち、仮説はノードの連なりとして表す。共通の過去を共有するので、ビームの並べ替えでコピーが要らず、リスコアもビームサーチのノードを参照できる。
> - ビームから外れた CTC 候補は、ビームサーチの同じステップに行として加えて計算する。重みの読み込みを共有でき、別途のリスコア（5.9 秒中 2.4 秒）がほぼなくなった。
> - `RecognizeOptions::keep_going` が false になると、次のエンコーダ層かデコーダのステップで `Cancelled` を投げて打ち切る。FULL モードの録音中の再認識を、停止時に止めるために使う。

---

## 5. ESP32-P4 PIE SIMD 最適化 (`kernels_pie.S`)

`Chibi-TTS_for_M5CoreP4X/components/chibi/src/kernels_pie.S` をそのまま基盤として移植し、ESP-IDF v5.5.5 の必須ワークアラウンドを継承する。
1. **`q3` レジスタは一切使用しない**（`portasm.S` が退避しないため `q0, q1, q2, q4, q5, q6, q7` のみ使用）
2. **`esp.lp.setup` を使用しない**（`hwlp_restore_if_used` バグ回避のため `addi/bnez` ループ）
3. **`.section .iram1` 配置**で PSRAM XIP 命令キャッシュミスを排除
4. **活用カーネル**
   - `pie_gemm_q4_row_mf`: Q4_1 per-row の 256-K タイル展開＋QACC 累算（全 Linear 層の主力）
   - `pie_gemm_s8_16_blk_mf`: Attention `Q@K^T` および `P@V` の 4 クエリ一括 GEMM
   - `pie_gemv_s8_16_multi` / `pie_gemm_s8_16_mf`: Q8 / Decoder 1〜4 ビーム実行用
   - **追加最適化**: `fast_math.h` に SiLU LUT（2048 点、`[-10, 10]`、8 KB）と Sigmoid LUT を追加し、`matmul_q4_row_fused_act_quant` で Conformer FF1/FF2 の `up(256→1024) + SiLU + int8 量子化` を 2 タイル SRAM 融合化する。
5. **重みの L2 自動先読み**（実装時に追加）: 重み領域に ROM の `Cache_Config_L2_Cache_Autoload` を設定した（FULL で約 5% 短縮）。

---

## 6. M5Unified アプリ層設計 (`main/`)

### 6.1 マイク入力（ES7210 / M5Unified）
- `M5.begin(cfg)` で `cfg.internal_mic = true; cfg.internal_spk = false;`（I2S0 競合回避）。
- `M5.Mic.config()` の確認: CoreP4X デフォルトは 24 kHz stereo（ES7210）。
  - `M5.Mic.record(buf, samples, 16000)` が ES7210 でそのまま 16 kHz 動作するか実機検証し、クロック制約で 24 kHz 固定が必要な場合は 3:2 ポリフェーズ/線形ダウンサンプル（24 kHz → 16 kHz）で取り込む。
- 録音バッファ: PSRAM に最大 20 秒分（`20 × 16000 × 2 B = 640 KB`）確保。リアルタイム音量メータ（RMS dBFS）および簡易エネルギー VAD（自動発話終了検出オプション）を実装。

> 実装:
> - `M5.Mic.record(..., 16000)` はそのまま 16 kHz で動いたので、リサンプリングは入れていない。0.1 秒ごとに読み、20 秒のバッファに貯める。音量メータはあるが、VAD は入れていない。
> - 録音のピークを 0.7 FS に揃える AGC（最大 32 倍）を付けた。
> - M5Unified のマイクタスクは優先度 2、DMA 64 ms が既定である。この設定では優先度 5 の認識タスクに押され、録音中に認識を走らせると音声の 33〜36% が抜けた。優先度を 7 に、DMA を 256×16 にして取りこぼしをなくした（PC で鳴らしたビープ 32/32）。

### 6.2 タッチ UI（480×480, `lgfxJapanGothic`）

```text
+--------------------------------------------------+
| chibi-asr       [FULL/FAST/STREAM]  [AGC ON/OFF] |  y: 0..56  ヘッダ
+--------------------------------------------------+
| ステータス / マイクレベルバー [||||||||    ]     |  y: 64..116
+--------------------------------------------------+
| [表示テキスト (漢字かな交じり、折返し 3〜4 行)]  |  y: 124..268
|                                                  |
| [かな読み (カタカナ、折返し 2 行)]               |  y: 274..338
+--------------------------------------------------+
| 計測: 総 1.42s / 音声 3.20s  RTF 0.44            |  y: 344..398
| 内訳: Fbank 2 + Enc 890 + CTC 95 + Dec 430 ms   |
+--------------------------------------------------+
|        [ ● 録音開始 / ■ 停止・認識 ]             |  y: 408..472  大ボタン
+--------------------------------------------------+
```

- **動作モード**（ヘッダのボタンで FULL / FAST / STREAM を切り替える。ECO はコマンドでだけ切り替える）

| モード | 録音中 | 停止後 |
|---|---|---|
| `STREAM` | 0.64 秒ごとに逐次 Encoder＋CTC の字幕（遅れ 0.4〜0.6 秒） | 残りの音声と末尾の無音で字幕を確定し（1 パス目）、録音全体を FULL で認識し直して置き換える（2 パス目） |
| `FULL` | 前の認識が終わるたびに、それまでの音声全体を認識し直して表示 | 走っている再認識を打ち切り、録音全体で確定 |
| `FAST` | なし | CTC のみ（デコーダ省略） |
| `ECO` | — | LUT とワークを PSRAM に退避し、内部 SRAM の空きを 220 KiB 以上にする |

> 実装: 計画では STREAM の確定にフルリスコアを使う予定だった。ライブ字幕（CTC のみ、先読みなし）の誤りが 8.6% と多かったため、停止後に録音全体を FULL で認識し直す 2 パス方式にした。FULL の録音中表示も、実装時に加えた。

### 6.3 LAN（HTTP、`net.cpp` + `tools/net_cmd.py`）

計画では USB Serial/JTAG で PCM を Base64 で送る予定だった。Linux はポートを開くと RTS/DTR を上げるため、そのたびにボードがリセットされた。そこで、音声のやり取りは LAN に移した。内蔵 EMAC と IP101GRI（RMII、REF_CLK は PHY から GPIO32）で DHCP を取り、HTTP サーバをコア 1 で動かす。

| エンドポイント | 動作 |
|---|---|
| `GET /info` / `GET /last` | ボードとメモリの状態 / 画面に出ている結果 |
| `GET /mode?m=full\|fast\|stream\|eco\|normal` | 動作モード切替 |
| `POST /recognize?kind=full\|ctc\|stream` | 送った 16 kHz WAV を実機で認識（`@RESULT` + `@TIME` を返す） |
| `GET /record?ms=` | ボタンと同じく録音・認識し、録った WAV を返す |
| `GET /rec.wav` / `GET /stereo.wav?ms=` | 最後の録音（AGC 前）/ 左右のマイクを別々に録音（診断用） |

Ethernet の DMA バッファで内部 SRAM が減り、エンコーダが 20% 遅くなった。そこで RX 10 / TX 6 に減らし、`SPIRAM_MALLOC_ALWAYSINTERNAL` を 2048 にした。

### 6.4 USB Serial/JTAG（`serial_proto.cpp` + `tools/serial_cmd.py`）

制御コマンドだけを残した: `PING` `INFO` `BENCH` `MODE` `PIE 0|1` `THREADS 1|2` `AGC 0|1` `MIC_TEST ms`。

---

## 7. 段階的開発マイルストーンと合格基準

| Stage | 内容 | 合格基準 | 結果 |
| :-: |---|---|---|
| Stage 1 | `tools/convert.py` + `components/chibi_asr/` + `host/` を PC でビルド・検証 | ステージ別（`log_mel`, `subsample`, `encode`, `kana_lp`, `text_lp`, `decoder_beam`, `recognize`, `stream`）を PyTorch 参照と比較し、日本語 10 文で CER 差 ≤ 1.0%・kana 一致 ≥ 98% | 達成。CER 差 0.00%、かなの差 0.37% |
| Stage 2 | CoreP4X ファームウェアビルド・`model.bin` 書込・起動確認 | ROM `tinfl` 展開＋CRC32 成功、PIE 自己テスト全 PASS、空き PSRAM ≥ 13 MiB、空き内部 SRAM ≥ 60 KiB（ECO ≥ 220 KiB） | 達成。展開 4.1 秒、空き PSRAM 14.5 MB、内部 SRAM 75 KiB（LAN 有効時）、ECO 227 KiB |
| Stage 3 | PC から実機へ WAV を送り、PC ホスト版と結果比較（実装では LAN 経由） | 全テスト文で 表示テキスト・かな・フレーム数が PC ホスト版と完全一致、RTF < 0.7（目標 0.4〜0.5） | 一致は達成（30/30）。RTF は FAST 0.58 のみ達成、FULL 1.07・STREAM 0.84 は未達 |
| Stage 4 | M5Unified ES7210 マイク録音＋480×480 タッチ UI＋リアルタイムストリーミング結合 | 実機マイク発話で録音→字幕表示→確定テキスト表示が安定動作、メモリリークなし | 動作は達成。マイク経由の CER は FULL 0.5%、STREAM 確定 1.0%。メモリリークは未確認 |
| Stage 5 | 速度・省メモリチューニング（SiLU 融合・KV キャッシュ最適化・ECO モード検証） | 3s/5s/10s/15s 発話の実測ベンチマーク収集・ドキュメント整備 | 達成（9 章） |

---

## 8. 既知のリスクと対策

1. **RoPE の実装差異**: `chibi-asr` は 前半/後半分割型 (`[x1*cos - x2*sin, x1*sin + x2*cos]`) であり、`chibi-tts` の偶数/奇数ペア型とは異なる。Stage 1 で `encode()` 出力テンソルを PyTorch と直接比較して早期検出する。→ 前半/後半分割型で実装し、Stage 1 で一致を確認した。
2. **ES7210 マイクのサンプリングレートとゲイン**: M5Unified の CoreP4X 設定は `24000 Hz / stereo / magnification=2` となっている。16 kHz 直接設定で I2S クロックや ES7210 レジスタが崩れる場合は 24 kHz で受信してソフト的に 16 kHz モノラル変換する。→ 16 kHz で直接動いた。
3. **長発話時のスタック・SRAM 不足**: Decoder 6 層＋Beam=4 でスタック消費が増えないよう、大配列は `SmallBuf` / `AlignedBuf` で PSRAM に逃がし、推論タスクスタックは 24〜32 KiB 確保する。→ ワーカー 24 KiB、認識タスク 32 KiB で動いている。
4. **モデル展開時間**: 12.68 MiB zlib 展開は CoreP4X で約 3.5〜4.0 秒（`Chibi-TTS` 10.49 MiB で 3.14 秒の実績から推算）。起動画面に進捗ステータスを表示する。→ 実測 4.1 秒。
5. **libm の差**（実装中に判明）: PC（glibc）と実機（newlib）で `logf` の最下位ビットが異なり、ストリーミングの結果が 1 文字変わった。計算に使う log と exp は `fast_math.h` の自前実装に統一した。
6. **LP RAM**（実装中に判明）: 内部 SRAM を優先する確保は `MALLOC_CAP_SIMD` 付きで HP 側（L2MEM）に限る。付けないと、L2MEM が埋まったときに低速な LP RAM（0x50108000）に置かれ、LAN 有効時にストリーミングの RTF が 1.54 まで悪化した。

---

## 9. 実装結果（2026-12-22）

### 9.1 計測結果

日本語 10 文（Chibi-TTS で合成、1.9〜4.3 秒）で測った。マイク関連の値は 2026-12-22 時点のファームウェア（LAN 有効）による。

PC 版 vs PyTorch fp32

- 表示テキストの CER は 0.00%（`eval_form` で比較。完全一致 9/10、残る 1 文は文末の句点だけの差）。
- かなの差は 0.37%、log-mel の最大誤差は 5e-5 である。
- エンコーダ出力の fp32 とのコサイン類似度は 0.978 である。これは Q4_1 化によるもので、重みを同じ Q4_1 にした PyTorch とは
  0.9995 以上一致する。
- ストリーミング CTC の CER は PyTorch fp32 に対して 2.35%、正解文に対して 3.72%（FULL は 0.47%）。逐次と一括の
  ストリーミングは 10/10 一致する。

実機 vs PC 版: full / ctc / stream の 30 件すべてで、表示テキスト・かな・フレーム数が一致した。

| モード | RTF（平均） | 内訳の例（3.57 秒の文） |
|---|---:|---|
| FULL | 1.07（最大 1.24） | Fbank 71 + Sub 408 + Enc 1385 + CTC 342 + Dec 1880 + リスコア 66 ms |
| FAST（CTC のみ） | 0.58 | Fbank 66 + Sub 411 + Enc 1395 + CTC 253 ms |
| STREAM（逐次） | 0.84（最大 0.93） | 前後 0.5 秒の無音込み。Fbank 74 + Sub 401 + Enc 2456 + CTC 99 ms |

長さ別の RTF（実機）

| 音声 | FULL | FAST | STREAM |
|---:|---:|---:|---:|
| 3.3 秒 | 0.90 | 0.59 | 0.67 |
| 5.7 秒 | 1.13 | 0.54 | 0.69 |
| 12.4 秒 | 1.27 | 0.54 | 0.72 |
| 16.5 秒 | 1.34 | 0.54 | 0.73 |

長さ別の表は無音の追加と LAN 対応の前に測った値である。

マイク経由（PC のスピーカーで再生）: 正解文に対する CER は、FULL が 0.5%（ファイルを直接送った場合と同じ）、STREAM の
確定結果が 1.0%、録音中のライブ字幕だけでは 8.6% である。

メモリ: PIE Q4_1 の行列積は 1 コアで 1.8、2 コアで 2.7 GMAC/s（C カーネルは 0.085）。モデル展開後の空き PSRAM は
14.5 MB、空き内部 SRAM は LAN 有効時で 75 KiB である。

### 9.2 FULL の速度

計画の目標 RTF < 0.7 には届いていない。次の 3 つで 1.31 から 1.07 にした。

- デコーダの Self-KV をノード単位で共有する（4.6）
- CTC 候補のリスコアをビームサーチの行に含める（4.6）
- 重み領域に L2 の自動先読みを設定する（5 章）

残りの時間はエンコーダとデコーダでほぼ半分ずつである。

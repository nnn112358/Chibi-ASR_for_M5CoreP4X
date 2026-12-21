# Chibi-ASR for M5Stack CoreP4X

[chibi-asr](https://github.com/simulacra-inc/chibi-asr) の `chibi-asr-base` v0.1.0（27.72M パラメータ）を、再学習なしで
M5Stack CoreP4X（ESP32-P4）に載せました。内蔵マイク（ES7210）で録った日本語を本体だけで認識し、表示テキストと読み（カナ）を
480×480 の液晶に出します。

![CoreP4X で音声認識している様子](assets/demo.gif)

動画: [X の投稿](https://x.com/nnn112358/status/2135122973216641527)

- 重みは Q4_1 per-row です（1D の重み・Depthwise・`subsample.conv1`・かな CTC ヘッドだけ F32）。zlib で圧縮した 12.7 MiB を
  Flash に置き、起動時に PSRAM へ展開します（4.1 秒）。
- 推論エンジン `components/chibi_asr/` は PC と実機で共通です。実機は PIE SIMD、PC は同じ整数演算の C カーネルで動くので、
  両者の認識結果は一致します。
- 計画と設計の記録は [docs/PLAN.md](docs/PLAN.md) にあります。

## 構成

| パス | 内容 |
|---|---|
| `components/chibi_asr/` | 推論エンジン。Fbank、Subsample、Conformer 12 層（一括と逐次ストリーミング）、CTC、Attention Decoder、リスコア |
| `main/` | CoreP4X アプリ。マイク録音、ライブ字幕、タッチ UI、USB シリアルのコマンド、LAN の HTTP サーバ |
| `host/` | PC 版 CLI `chibi_asr_host` と、PyTorch 参照実装との比較 `verify.py` |
| `tools/convert.py` | `model.safetensors` と `config.json` から `model.bin` を作る |
| `tools/net_cmd.py` | LAN 経由の操作。WAV の認識、PC 版との一致確認、録音の取得 |
| `tools/serial_cmd.py` | USB シリアル経由の操作。情報表示、ベンチマーク、モード切り替え |

## ビルドと書き込み

ESP-IDF v5.5.x を使います。M5Unified は IDF Component Manager が取ってきます。

```sh
# 1. 公式の重みを取ってきて model.bin を作る
hf download simulacra-inc/chibi-asr model.safetensors config.json --local-dir weights
uv run --no-project --with numpy python tools/convert.py --weights weights --out model.bin

# 2. ファームウェアを書き込み、model.bin を model パーティション（0x210000）に書く
. ~/esp/esp-idf/export.sh
idf.py set-target esp32p4 && idf.py build
idf.py -p /dev/ttyACM0 flash
esptool.py --chip esp32p4 -p /dev/ttyACM0 -b 921600 write_flash 0x210000 model.bin
```

アプリのパーティションは 0x1F0000 で、残りは 2% です。

## 使い方

画面のボタンで録音を開始・停止します。ヘッダのボタンでモードと AGC を切り替えます。AGC は録音のピークを 0.7 FS に
揃えます（最大 32 倍）。

| モード | 録音中 | 停止後 |
|---|---|---|
| `STREAM` | 0.64 秒ごとに逐次ストリーミングの CTC で字幕を出す（遅れ 0.4〜0.6 秒） | 残りの音声で字幕を確定し（1 パス目）、録音全体を FULL で認識し直して置き換える（2 パス目） |
| `FULL` | 前の認識が終わるたびに、それまでの音声全体を認識し直して表示する | 走っている再認識を打ち切り、録音全体で確定する |
| `FAST` | なし | CTC だけで認識する（デコーダを省略） |

どのモードも、音声の前後に 0.5 秒の無音を足して認識します（`config.json` の `pad`）。

### LAN（HTTP）

LAN ケーブルをつなぐと DHCP でアドレスを取り、画面のステータスに `LAN: http://<IP>/` と出ます。

| エンドポイント | 内容 |
|---|---|
| `GET /info` | ボードとメモリの状態 |
| `GET /last` | 画面に出ている結果（status / text / kana / headline / detail / busy） |
| `GET /mode?m=full\|fast\|stream\|eco\|normal` | モードの切り替え |
| `POST /recognize?kind=full\|ctc\|stream` | 送った 16 kHz モノラル WAV を認識して `@RESULT` と `@TIME` を返す |
| `GET /record?ms=5000` | ボタンと同じく録音して認識し、録った WAV を返す |
| `GET /rec.wav` | 最後の録音（AGC 前） |
| `GET /stereo.wav?ms=6000` | 左右のマイクを別々に録音する |

`tools/net_cmd.py` はこれらをまとめたものです。

```sh
export CHIBI_ASR_URL=http://<IP>
N="uv run --no-project python tools/net_cmd.py"
$N info
$N recog a.wav --kind full
$N verify a.wav b.wav            # full / ctc / stream で実機と PC 版の一致を確かめ、RTF を出す
$N record 5000 out.wav           # 5 秒録音して認識
```

### USB シリアル

コマンドは `PING` `INFO` `BENCH` `MODE full|fast|stream|eco|normal` `PIE 0|1` `THREADS 1|2` `AGC 0|1` `MIC_TEST ms`
です。`tools/serial_cmd.py`（`uv run --no-project --with pyserial python tools/serial_cmd.py info` など）から送れます。

### PC 版

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release && cmake --build host/build -j
host/build/chibi_asr_host model.bin a.wav [--ctc-only | --stream | --inc-stream]
```

`host/verify.py` は、PC 版と PyTorch 参照実装（[chibi-asr](https://github.com/simulacra-inc/chibi-asr) の Python
パッケージ）の結果を段ごとに比べます。テスト文の音声は
[Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X) の PC 版で合成するので、その実行ファイルと
モデルを `--tts-host` と `--tts-model` で渡します。

## 計測結果（2026-12-22）

日本語 10 文（Chibi-TTS で合成、1.9〜4.3 秒）で測りました。

**PC 版 vs PyTorch fp32**

- 表示テキストの CER は 0.00% です（`eval_form` で比較。完全一致 9/10、残る 1 文は文末の句点だけの差）。
- かなの差は 0.37%、log-mel の最大誤差は 5e-5 です。
- エンコーダ出力の fp32 とのコサイン類似度は 0.978 です。これは Q4_1 化によるもので、重みを同じ Q4_1 にした PyTorch とは
  0.9995 以上一致します。
- ストリーミング CTC の CER は、PyTorch fp32 に対して 2.35%、正解文に対して 3.72% です（FULL は 0.47%）。逐次と一括の
  ストリーミングは 10/10 一致します。

**実機 vs PC 版**: full / ctc / stream の 30 件すべてで、表示テキスト・かな・フレーム数が一致しました。

| モード | RTF（平均） | 内訳の例（3.57 秒の文） |
|---|---:|---|
| FULL | 1.07（最大 1.24） | Fbank 71 + Sub 408 + Enc 1385 + CTC 342 + Dec 1880 + リスコア 66 ms |
| FAST（CTC のみ） | 0.58 | Fbank 66 + Sub 411 + Enc 1395 + CTC 253 ms |
| STREAM（逐次） | 0.84（最大 0.93） | 前後 0.5 秒の無音込み。Fbank 74 + Sub 401 + Enc 2456 + CTC 99 ms |

**長さ別の RTF（実機）**

| 音声 | FULL | FAST | STREAM |
|---:|---:|---:|---:|
| 3.3 秒 | 0.90 | 0.59 | 0.67 |
| 5.7 秒 | 1.13 | 0.54 | 0.69 |
| 12.4 秒 | 1.27 | 0.54 | 0.72 |
| 16.5 秒 | 1.34 | 0.54 | 0.73 |

長さ別の表は、無音の追加と LAN 対応の前に測った値です。

**マイク経由（PC のスピーカーで再生）**: 正解文に対する CER は、FULL が 0.5%（ファイルを直接送った場合と同じ）、STREAM の
確定結果が 1.0% です。録音中のライブ字幕だけを見ると 8.6% です。

**メモリ**: PIE Q4_1 の行列積は 1 コアで 1.8、2 コアで 2.7 GMAC/s です（C カーネルは 0.085）。モデル展開後の空き PSRAM は
14.5 MB、空き内部 SRAM は LAN 有効時で 75 KiB です。

## 実装の注意点

- **LP RAM**: 内部 SRAM を優先する確保には `MALLOC_CAP_SIMD` を付け、HP 側（L2MEM）に限っています。付けないと、L2MEM が
  埋まったときに低速な LP RAM（0x50108000）に置かれ、LAN 有効時にストリーミングの RTF が 1.54 まで悪化しました。
- **マイクの取りこぼし**: M5Unified のマイクタスクの優先度を 7 に上げ、DMA バッファを 256×16 にしています。既定のままでは
  認識タスクに押されて、録音中に認識を走らせるモードで音声の 33〜36% が抜けていました。
- **libm**: PC（glibc）と実機（newlib）で `logf` の最下位ビットが異なり、ストリーミングの結果が 1 文字変わりました。そのため、
  計算に使う log と exp は自前の実装に統一しています。
- **FULL の速度**: 計画の目標 RTF < 0.7 には届いていません。デコーダの K/V をノード単位で共有する、CTC 候補のリスコアを
  ビームサーチの行に含める、重み領域に L2 の自動先読みを設定する、の 3 つで 1.31 から 1.07 にしました。残りの時間は
  エンコーダとデコーダでほぼ半分ずつです。

## ライセンス

コードは Apache-2.0 です（[LICENSE](LICENSE)）。モデル `chibi-asr-base` は simulacra-inc による Apache-2.0 で、学習データの
クレジットは [Hugging Face のモデル](https://huggingface.co/simulacra-inc/chibi-asr)の `config.json` の `data` にあります。M5Unified / M5GFX は MIT です。

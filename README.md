# Chibi-ASR for M5Stack CoreP4X

[chibi-asr](https://github.com/simulacra-inc/chibi-asr) の `chibi-asr-base` v0.1.0（27.72M パラメータ）を、再学習なしで
M5Stack CoreP4X（ESP32-P4）に載せました。内蔵マイク（ES7210）で録った日本語を本体だけで認識し、表示テキストと読み（カナ）を
480×480 の液晶に出します。

![CoreP4X で音声認識している様子](assets/demo.gif)

動画: [X の投稿](https://x.com/nnn112358/status/2135122973216641527)

- 重みは Q4_1 per-row（ALS 最適化）です（1D の重み・Depthwise・`subsample.conv1`・かな CTC ヘッドだけ F32）。`--fp16-aux` で
  補助配列を FP16 プレーン圧縮した 12.29 MiB（標準は 13.02 MiB）を Flash に置き、起動時に PSRAM へ展開します（4.1 秒）。
- 推論エンジン `components/chibi_asr/` は PC と実機で共通です。実機は PIE SIMD、PC は同じ整数演算の C カーネルで動くので、
  両者の認識結果は一致します。
- 計画と設計の記録は [docs/PLAN.md](docs/PLAN.md) にあります。

## 構成

| パス | 内容 |
|---|---|
| `components/chibi_asr/` | 推論エンジン。Fbank、Subsample、Conformer 12 層（一括と逐次ストリーミング）、CTC、Attention Decoder、リスコア |
| `main/` | CoreP4X アプリ。マイク録音、ライブ字幕、タッチ UI、LAN の HTTP サーバ |
| `host/` | PC 版 CLI `chibi_asr_host` と、PyTorch 参照実装との比較 `verify.py` |
| `tools/convert.py` | `model.safetensors` と `config.json` から `model.bin` を作る |
| `tools/net_cmd.py` | LAN 経由の操作。WAV の認識、録音 |

## ビルドと書き込み

ESP-IDF v5.5.x を使います。M5Unified は IDF Component Manager が取ってきます。

```sh
# 1. 公式の重みを取ってきて model.bin を作る（--fp16-aux で 12.29 MiB、--ctc-only でデコーダ除外 8.97 MiB）
hf download simulacra-inc/chibi-asr model.safetensors config.json --local-dir weights
uv run --no-project --with numpy python tools/convert.py --weights weights --fp16-aux --out model.bin

# 2. ファームウェアを書き込み、model.bin を model パーティション（0x210000）に書く
. ~/esp/esp-idf/export.sh
idf.py set-target esp32p4 && idf.py build
idf.py -p /dev/ttyACM0 flash
esptool.py --chip esp32p4 -p /dev/ttyACM0 -b 921600 write_flash 0x210000 model.bin
```

アプリのパーティションは 0x1F0000 で、残りは 2% です。

ビルド済みのイメージは [Releases](https://github.com/nnn112358/Chibi-ASR_for_M5CoreP4X/releases) にあります。
ファームウェアとモデルをまとめてあるので、0x0 に 1 回書くだけで動きます。

```sh
esptool.py --chip esp32p4 -p /dev/ttyACM0 -b 921600 write_flash 0x0 chibi-asr-corep4x-v0.1.0.bin
```

## 使い方

画面のボタンで録音を開始・停止します。ヘッダのボタンでモードと AGC を切り替えます。AGC は録音のピークを 0.7 FS に
揃えます（最大 32 倍）。

| モード | 録音中 | 停止後 |
|---|---|---|
| `STREAM` | 0.64 秒ごとに逐次ストリーミングの CTC で字幕を出す（遅れ 0.4〜0.6 秒） | 残りの音声で字幕を確定し（1 パス目）、録音全体を FULL で認識し直して置き換える（2 パス目） |
| `FULL` | 前の認識が終わるたびに、それまでの音声全体を認識し直して表示する | 実行中の再認識を打ち切り、録音全体で確定する |
| `FAST` | なし | CTC だけで認識する（デコーダを省略） |

どのモードも音声の前後に 0.5 秒の無音を足して認識します（`config.json` の `pad`）。

### LAN（HTTP）

LAN ケーブルをつなぐと DHCP でアドレスを取り、画面のステータスに `LAN: http://<IP>/` と出ます。

HTTP サーバには認証がありません。同じネットワークにいる人なら誰でも、マイクで録音したり録音を取り出したりできるので、自宅など信頼できるネットワークでだけつないでください。

| エンドポイント | 内容 |
|---|---|
| `GET /info` | ボードとメモリの状態 |
| `GET /last` | 画面に出ている結果（status / text / kana / headline / detail / busy） |
| `GET /mode?m=full\|fast\|stream\|eco\|normal` | モードの切り替え |
| `POST /recognize?kind=full\|ctc\|stream` | 送った 16 kHz モノラル WAV を認識して `@RESULT` と `@TIME` を返す |
| `GET /record?ms=5000` | ボタンと同じく録音して認識し、録った WAV を返す |

`tools/net_cmd.py` はこれらをまとめたものです。

```sh
export CHIBI_ASR_URL=http://<IP>
N="uv run --no-project python tools/net_cmd.py"
$N info
$N recog a.wav --kind full
$N record 5000 out.wav           # 5 秒録音して認識
```

### PC 版

```sh
cmake -S host -B host/build -DCMAKE_BUILD_TYPE=Release && cmake --build host/build -j
host/build/chibi_asr_host model.bin a.wav [--ctc-only | --stream | --inc-stream]
```

`host/verify.py` は PC 版と PyTorch 参照実装（[chibi-asr](https://github.com/simulacra-inc/chibi-asr) の Python
パッケージ）の結果を段ごとに比べます。テスト文の音声は
[Chibi-TTS_for_M5CoreP4X](https://github.com/nnn112358/Chibi-TTS_for_M5CoreP4X) の PC 版で合成するので、その実行ファイルと
モデルを `--tts-host` と `--tts-model` で渡します。

## 謝辞・参考

高速化・省メモリ・モデル小サイズ化の改善にあたり、以下のリポジトリの実装を参考にしました。

- [Corvelis/chibi-asr-tts-esp32](https://github.com/Corvelis/chibi-asr-tts-esp32): ESP32-P4 PIE Q4_1 アセンブリ（2 系統アンパック・4× アンロール・activation 先読み）、Q4_1 行列積の 2 コア出力列分割・共有 SRAM ステージング・1 パス融合 FF-Up、半サイズ 256 点複素 FFT・無音スキップ、Subsample 境界重複排除・バッチ最終投影、Encoder 条件付き SRAM 配置、CTC-only 時の `log_softmax` スキップ、FP16 バイトプレーン圧縮
- [ochisamu/stackchan-offline-talk](https://github.com/ochisamu/stackchan-offline-talk): Q4_1 per-row 量子化の ALS 最適化、かな CTC ヘッドの 2 フレーム重み共有 `linear_f32`、`.down.weight` のみの選択的 `row_sum` 確保
- [afjk/atoms3r-offline-voice](https://github.com/afjk/atoms3r-offline-voice): ALS 量子化・2 フレーム共有 `linear_f32`・省メモリ最適化

## ライセンス

コードは Apache-2.0 です（[LICENSE](LICENSE)）。モデル `chibi-asr-base` は simulacra-inc による Apache-2.0 で、学習データの
クレジットは [Hugging Face のモデル](https://huggingface.co/simulacra-inc/chibi-asr)の `config.json` の `data` にあります。M5Unified / M5GFX は MIT です。

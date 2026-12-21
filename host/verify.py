# Author: @nnn112358 (https://github.com/nnn112358)
# Chibi-ASR for M5Stack CoreP4X - Stage 1 Verification (PyTorch fp32 vs C++ host engine)
# SPDX-License-Identifier: Apache-2.0
import argparse
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

import chibi_asr
from chibi_asr.text import eval_form, kana_only

HERE = Path(__file__).resolve().parent

SENTENCES = [
    ("yamato", "今日はとてもいい天気ですね。"),
    ("mio",    "明日の午後三時に東京駅で待ち合わせしましょう。"),
    ("yamato", "マイコン単体で日本語の音声認識が動いています。"),
    ("mio",    "コーヒーを二杯とサンドイッチを一つください。"),
    ("yamato", "最近の人工知能技術は驚くほどのスピードで進化しています。"),
    ("mio",    "すみません、一番近いコンビニはどこにありますか？"),
    ("yamato", "気温は二十五度、湿度は六十パーセントです。"),
    ("mio",    "昨日は雨だったので、家でゆっくり本を読みました。"),
    ("yamato", "新しいプロジェクトの計画について会議を開きます。"),
    ("mio",    "おはようございます。今日も一日よろしくお願いします。"),
]


def load_wav_16k(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        sr, ch, n = w.getframerate(), w.getnchannels(), w.getnframes()
        pcm = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        out_n = int(round(len(pcm) * 16000 / sr))
        pos = np.arange(out_n, dtype=np.float64) * (sr / 16000.0)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, len(pcm) - 1)
        frac = (pos - i0).astype(np.float32)
        pcm = (1.0 - frac) * pcm[i0] + frac * pcm[i1]
    return pcm.astype(np.float32)


def save_wav_16k(path: str, samples: np.ndarray):
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def edit_dist(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
    return dp[-1]


def run_host(host_bin: Path, model_bin: Path, wav_path: str, extra: list[str] = []) -> dict:
    p = subprocess.run([str(host_bin), str(model_bin), wav_path, *extra], capture_output=True, text=True, check=True)
    out = {}
    for line in p.stdout.splitlines():
        if line.startswith("TEXT: "): out["text"] = line[6:]
        elif line.startswith("KANA: "): out["kana"] = line[6:]
        elif line.startswith("CTC:  "): out["ctc"] = line[6:]
        elif line.startswith("FRAMES: "): out["frames"] = int(line[8:])
        elif line.startswith("TIME: "): out["time"] = line[6:]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=HERE.parent / "weights")
    ap.add_argument("--model", type=Path, default=HERE.parent / "model.bin")
    ap.add_argument("--host", type=Path, default=HERE / "build/chibi_asr_host")
    # The test sentences are spoken by Chibi-TTS_for_M5CoreP4X's PC host
    ap.add_argument("--tts-host", type=Path, default=os.environ.get("CHIBI_TTS_HOST"),
                    help="Chibi-TTS host binary (env CHIBI_TTS_HOST)")
    ap.add_argument("--tts-model", type=Path, default=os.environ.get("CHIBI_TTS_MODEL"),
                    help="Chibi-TTS model.bin (env CHIBI_TTS_MODEL)")
    args = ap.parse_args()
    if args.tts_host is None or args.tts_model is None:
        ap.error("give --tts-host and --tts-model (or CHIBI_TTS_HOST and CHIBI_TTS_MODEL)")

    rec_py = chibi_asr.load(str(args.weights), device="cpu")

    with tempfile.TemporaryDirectory() as td:
        wav_paths = []
        for i, (voice, txt) in enumerate(SENTENCES):
            raw_wav = os.path.join(td, f"raw_{i}.wav")
            w16 = os.path.join(td, f"s_{i}.wav")
            subprocess.run([str(args.tts_host), str(args.tts_model), txt, "--voice", voice, "-o", raw_wav],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            save_wav_16k(w16, load_wav_16k(raw_wav))
            # Read back so PyTorch sees the same int16-rounded samples as the C++ host
            wav_paths.append((txt, w16, load_wav_16k(w16)))

        # 1. Stage-by-stage numerical check on utterance 0
        mel_path = os.path.join(td, "mel.f32")
        enc_path = os.path.join(td, "enc.f32")
        run_host(args.host, args.model, wav_paths[0][1], ["--dump-mel", mel_path, "--dump-enc", enc_path])
        py_mel = rec_py.log_mel(wav_paths[0][2]).numpy()
        cpp_mel = np.fromfile(mel_path, dtype=np.float32).reshape(py_mel.shape)
        py_enc = rec_py.encode(torch.from_numpy(py_mel)).numpy()
        cpp_enc = np.fromfile(enc_path, dtype=np.float32).reshape(py_enc.shape)
        mel_err = np.max(np.abs(py_mel - cpp_mel))
        enc_cos = float(np.sum(py_enc * cpp_enc) / (np.linalg.norm(py_enc) * np.linalg.norm(cpp_enc) + 1e-12))
        enc_rmse = float(np.sqrt(np.mean((py_enc - cpp_enc) ** 2)))
        print(f"[Stage Check] log_mel max_abs_diff = {mel_err:.6f}")
        print(f"[Stage Check] encode  cosine_sim   = {enc_cos:.6f}, rmse = {enc_rmse:.4f}")

        # 2. Full recognize + stream + incremental stream over 10 utterances
        err_gt = tot_gt = err_py = tot_py = err_kn = tot_kn = 0
        exact_py = 0
        inc_match = stream_py = 0
        err_st = tot_st = err_sg = tot_sg = 0
        pad = np.zeros(round(rec_py.config.decoding.pad * rec_py.config.audio.sample_rate), np.float32)
        print("\n=== 10-Sentence Stage 1 Accuracy Verification ===")
        for idx, (gt, w16, samples) in enumerate(wav_paths):
            r_py = rec_py.recognize(samples)
            r_cpp = run_host(args.host, args.model, w16)
            s_cpp = run_host(args.host, args.model, w16, ["--stream"])
            is_cpp = run_host(args.host, args.model, w16, ["--inc-stream"])

            g, hp, hc = eval_form(gt), eval_form(r_py.text), eval_form(r_cpp["text"])
            err_gt += edit_dist(g, hc); tot_gt += len(g)
            err_py += edit_dist(hp, hc); tot_py += len(hp)
            err_kn += edit_dist(kana_only(r_py.kana), kana_only(r_cpp["kana"])); tot_kn += len(kana_only(r_py.kana))
            if r_py.text == r_cpp["text"]: exact_py += 1
            if s_cpp["ctc"] == is_cpp["ctc"] and s_cpp["kana"] == is_cpp["kana"]: inc_match += 1
            # The C++ streams start and end in `pad` seconds of silence, as recognize does
            s_py = rec_py.stream(np.concatenate([pad, samples, pad]))
            if s_py.ctc == s_cpp["ctc"]: stream_py += 1
            err_st += edit_dist(eval_form(s_py.ctc), eval_form(is_cpp["ctc"])); tot_st += max(1, len(eval_form(s_py.ctc)))
            err_sg += edit_dist(g, eval_form(is_cpp["ctc"])); tot_sg += len(g)

            mark = "OK" if r_py.text == r_cpp["text"] else "!="
            print(f"  [{idx}] {mark} Py={r_py.text} | C++={r_cpp['text']} | {r_cpp.get('time', '')}")
            if mark != "OK":
                print(f"       PyKana={r_py.kana} | C++Kana={r_cpp['kana']}")
            if s_cpp["ctc"] != is_cpp["ctc"]:
                print(f"       STREAM MISMATCH: batch={s_cpp['ctc']} vs inc={is_cpp['ctc']}")
            if s_py.ctc != s_cpp["ctc"]:
                print(f"       stream Py={s_py.ctc} | C++={s_cpp['ctc']}")

        print(f"\nSummary:")
        print(f"  CER (C++ vs GT):      {100 * err_gt / tot_gt:.2f}%")
        print(f"  CER (C++ vs PyTorch): {100 * err_py / tot_py:.2f}%")
        print(f"  Kana diff (vs Py):    {100 * err_kn / tot_kn:.2f}%")
        print(f"  Exact match (vs Py):  {exact_py}/{len(wav_paths)}")
        print(f"  Stream batch==inc:    {inc_match}/{len(wav_paths)}")
        print(f"  Stream CTC == Py:     {stream_py}/{len(wav_paths)}")
        print(f"  Stream CER (vs Py):   {100 * err_st / tot_st:.2f}%")
        print(f"  Stream CER (vs GT):   {100 * err_sg / tot_sg:.2f}%")


if __name__ == "__main__":
    main()

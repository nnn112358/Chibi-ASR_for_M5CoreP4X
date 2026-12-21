# Author: @nnn112358 (https://github.com/nnn112358)
# Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
# SPDX-License-Identifier: Apache-2.0
"""LAN (HTTP) での CoreP4X とのやり取り: 認識・PC ホスト版との比較・録音の取り出し。

URL は --url か環境変数 CHIBI_ASR_URL（例 http://192.168.1.50）。アドレスは画面のステータスかシリアルの INFO の ip=。

  uv run --no-project python tools/net_cmd.py info
  uv run --no-project python tools/net_cmd.py mode full              # full / fast / stream / eco / normal
  uv run --no-project python tools/net_cmd.py recog a.wav --kind full
  uv run --no-project python tools/net_cmd.py verify a.wav b.wav      # 実機と PC ホスト版の完全一致と RTF (Stage 3)
  uv run --no-project python tools/net_cmd.py rec out.wav             # 最後にボタンで録った音声（AGC 前）
  uv run --no-project python tools/net_cmd.py record 5000 out.wav     # いまのモードで録音（録音中の認識込み）
  uv run --no-project python tools/net_cmd.py stereo 6000 out.wav     # 左右のマイクを別々に録音
"""
import argparse
import io
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import wave
from array import array
from pathlib import Path

HERE = Path(__file__).resolve().parent
RATE = 16000


def load_pcm16(path: str) -> array:
    """WAV -> 16 kHz mono int16, resampled linearly and averaged over channels as host/main.cpp does."""
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: need 16-bit PCM")
        ch, sr, n = w.getnchannels(), w.getframerate(), w.getnframes()
        raw = array("h", w.readframes(n))
    if sys.byteorder != "little":
        raw.byteswap()
    mono = [sum(raw[i * ch + c] for c in range(ch)) / (32768.0 * ch) for i in range(n)]
    if sr != RATE:
        out_n = round(n * RATE / sr)
        step = sr / RATE
        res = []
        for i in range(out_n):
            pos = i * step
            i0 = int(pos)
            i1 = min(i0 + 1, n - 1)
            f = pos - i0
            res.append((1 - f) * mono[i0] + f * mono[i1])
        mono = res
    return array("h", (max(-32768, min(32767, round(v * 32768.0))) for v in mono))


def save_pcm16(path: str, pcm: array):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


class Device:
    def __init__(self, url: str):
        self.url = url.rstrip("/")

    def get(self, path: str, timeout: float = 60.0):
        try:
            return urllib.request.urlopen(self.url + path, timeout=timeout)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path}: HTTP {e.code} {e.read().decode(errors='replace').strip()}") from None

    def text(self, path: str, timeout: float = 60.0) -> str:
        return self.get(path, timeout).read().decode("utf-8").strip()

    def recognize(self, pcm: array, kind: str) -> dict:
        """Sends int16 PCM as a WAV and returns the device's result and timing."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(pcm.tobytes())
        req = urllib.request.Request(f"{self.url}/recognize?kind={kind}", data=buf.getvalue(), method="POST")
        try:
            body = urllib.request.urlopen(req, timeout=max(60.0, len(pcm) / RATE * 10)).read().decode("utf-8")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"recognize: HTTP {e.code} {e.read().decode(errors='replace').strip()}") from None
        out = {}
        for line in body.splitlines():
            if line.startswith("@ERR"):
                raise RuntimeError(line)
            if line.startswith("@RESULT "):
                parts = line[len("@RESULT "):].split("\t")
                parts += [""] * (4 - len(parts))
                out.update(frames=int(parts[0]), text=parts[1], kana=parts[2], ctc=parts[3])
            elif line.startswith("@TIME "):
                out["time"] = dict(kv.split("=", 1) for kv in line[6:].split())
        return out

    def save(self, path: str, out: str, timeout: float = 60.0) -> dict:
        r = self.get(path, timeout)
        data = r.read()
        Path(out).write_bytes(data)
        return dict(r.headers)


def run_host(host: Path, model: Path, wav_path: str, kind: str) -> dict:
    extra = {"full": [], "ctc": ["--ctc-only"], "stream": ["--inc-stream"]}[kind]
    p = subprocess.run([str(host), str(model), wav_path, *extra], capture_output=True, text=True, check=True)
    out = {}
    for line in p.stdout.splitlines():
        for key, tag in (("text", "TEXT: "), ("kana", "KANA: "), ("ctc", "CTC:  ")):
            if line.startswith(tag):
                out[key] = line[len(tag):]
        if line.startswith("FRAMES: "):
            out["frames"] = int(line[8:])
    return out


def cmd_recog(dev: Device, args):
    for path in args.wavs:
        pcm = load_pcm16(path)
        r = dev.recognize(pcm, args.kind)
        t = r.get("time", {})
        print(f"{path}: {r.get('text', '')}")
        print(f"  kana={r.get('kana', '')} frames={r.get('frames')} total={t.get('total')}ms "
              f"audio={t.get('audio_s')}s rtf={t.get('rtf')} work_psram={t.get('work_psram')}")


def cmd_verify(dev: Device, args):
    kinds = args.kinds.split(",")
    total = ok = 0
    rtfs = []
    with tempfile.TemporaryDirectory() as td:
        for idx, path in enumerate(args.wavs):
            pcm = load_pcm16(path)
            w16 = str(Path(td) / f"{idx}.wav")
            save_pcm16(w16, pcm)  # host and device get the same int16 samples
            for kind in kinds:
                d = dev.recognize(pcm, kind)
                h = run_host(args.host, args.model, w16, kind)
                keys = ("text", "kana", "frames") if kind != "stream" else ("ctc", "kana", "frames")
                same = all(d.get(k) == h.get(k) for k in keys)
                total += 1
                ok += same
                rtf = float(d.get("time", {}).get("rtf", "nan"))
                if kind == "full":
                    rtfs.append(rtf)
                print(f"[{idx}:{kind}] {'OK' if same else 'NG'} rtf={rtf:.3f} dev={d.get(keys[0])}")
                if not same:
                    for k in keys:
                        if d.get(k) != h.get(k):
                            print(f"    {k}: dev={d.get(k)!r} host={h.get(k)!r}")
    print(f"\nmatch {ok}/{total}" + (f", FULL RTF mean {sum(rtfs) / len(rtfs):.3f} max {max(rtfs):.3f}" if rtfs else ""))
    return 0 if ok == total else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("CHIBI_ASR_URL"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("last")
    p = sub.add_parser("mode")
    p.add_argument("mode", choices=["full", "fast", "stream", "eco", "normal"])
    p = sub.add_parser("recog")
    p.add_argument("wavs", nargs="+")
    p.add_argument("--kind", choices=["full", "ctc", "stream"], default="full")
    p = sub.add_parser("verify")
    p.add_argument("wavs", nargs="+")
    p.add_argument("--host", type=Path, default=HERE.parent / "host/build/chibi_asr_host")
    p.add_argument("--model", type=Path, default=HERE.parent / "model.bin")
    p.add_argument("--kinds", default="full,ctc,stream")
    p = sub.add_parser("rec", help="the last recording (before AGC)")
    p.add_argument("out")
    p = sub.add_parser("record", help="record in the current mode, as the button does")
    p.add_argument("ms", type=int)
    p.add_argument("out")
    p = sub.add_parser("stereo", help="the codec's two channels separately")
    p.add_argument("ms", type=int)
    p.add_argument("out")
    args = ap.parse_args()
    if not args.url:
        ap.error("give --url or set CHIBI_ASR_URL (the address is on the screen)")

    dev = Device(args.url)
    if args.cmd == "info":
        print(dev.text("/info"))
    elif args.cmd == "last":
        print(dev.text("/last"))
    elif args.cmd == "mode":
        print(dev.text(f"/mode?m={args.mode}"))
    elif args.cmd == "recog":
        cmd_recog(dev, args)
    elif args.cmd == "verify":
        return cmd_verify(dev, args)
    elif args.cmd == "rec":
        dev.save("/rec.wav", args.out)
        print(args.out)
    elif args.cmd == "record":
        h = dev.save(f"/record?ms={args.ms}", args.out, timeout=args.ms / 1000 + 60)
        n, wall = int(h["X-Samples"]), float(h["X-Wall-Ms"])
        print(f"{args.out}: {n} samples in {wall:.0f} ms ({n / (wall * RATE / 1000):.3f} of real time)")
    elif args.cmd == "stereo":
        dev.save(f"/stereo.wav?ms={args.ms}", args.out, timeout=args.ms / 1000 + 60)
        print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

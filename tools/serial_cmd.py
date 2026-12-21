# Author: @nnn112358 (https://github.com/nnn112358)
# Chibi-ASR for M5Stack CoreP4X (ESP32-P4)
# SPDX-License-Identifier: Apache-2.0
"""USB Serial/JTAG での CoreP4X の制御（情報・ベンチ・モード・マイクテスト）。音声のやり取りは tools/net_cmd.py（LAN）。

  uv run --no-project --with pyserial python tools/serial_cmd.py info
  uv run --no-project --with pyserial python tools/serial_cmd.py bench
  uv run --no-project --with pyserial python tools/serial_cmd.py mode full
  uv run --no-project --with pyserial python tools/serial_cmd.py mictest 3000
"""
import argparse
import sys
import time
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent
RATE = 16000


class Device:
    def __init__(self, port: str, timeout: float = 60.0):
        # The USB Serial/JTAG bridge resets the chip while RTS is high and DTR low. Linux raises both on open, and
        # pyserial lowers DTR before RTS, which passes through that state: lower RTS first.
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, 115200, 0.5
        self.ser.open()
        self.ser.rts = False
        self.ser.dtr = False
        # Closing the port drops DTR on Linux (HUPCL), which resets the board too
        if sys.platform.startswith("linux"):
            import termios
            attrs = termios.tcgetattr(self.ser.fd)
            attrs[2] &= ~termios.HUPCL
            termios.tcsetattr(self.ser.fd, termios.TCSANOW, attrs)
        self.timeout = timeout
        time.sleep(0.2)
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()

    def send(self, cmd: str, flush_input: bool = True):
        if flush_input:
            self.ser.reset_input_buffer()
        self.ser.write((cmd + "\n").encode("utf-8"))
        self.ser.flush()

    def read_lines_until(self, prefixes, timeout=None):
        """Lines starting with '@' up to and including the first one with one of `prefixes`."""
        deadline = time.time() + (timeout or self.timeout)
        buf, seen = b"", []
        while time.time() < deadline:
            chunk = self.ser.read(4096)
            if not chunk:
                continue
            buf += chunk
            while b"\n" in buf:
                raw, buf = buf.split(b"\n", 1)
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("@"):
                    continue
                seen.append(line)
                if any(line.startswith(p) for p in prefixes):
                    return seen
        raise TimeoutError(f"timeout waiting for {prefixes}; got {seen}")

    def command(self, cmd: str, prefixes, timeout=None) -> str:
        self.send(cmd)
        return self.read_lines_until(prefixes, timeout)[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyACM0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    sub.add_parser("info")
    sub.add_parser("bench")
    p = sub.add_parser("mode")
    p.add_argument("mode", choices=["full", "fast", "stream", "eco", "normal"])
    p = sub.add_parser("pie")
    p.add_argument("enable", type=int, choices=[0, 1])
    p = sub.add_parser("threads")
    p.add_argument("n", type=int, choices=[1, 2])
    p = sub.add_parser("agc")
    p.add_argument("enable", type=int, choices=[0, 1])
    p = sub.add_parser("mictest")
    p.add_argument("ms", type=int, nargs="?", default=3000)
    args = ap.parse_args()

    dev = Device(args.port)
    try:
        if args.cmd == "ping":
            print(dev.command("PING", ["@PONG"]))
        elif args.cmd == "info":
            print(dev.command("INFO", ["@INFO", "@ERR"]))
        elif args.cmd == "bench":
            print(dev.command("BENCH", ["@BENCH", "@ERR"], timeout=120))
        elif args.cmd == "mode":
            print(dev.command(f"MODE {args.mode}", ["@OK", "@ERR"]))
        elif args.cmd == "pie":
            print(dev.command(f"PIE {args.enable}", ["@OK", "@ERR"]))
        elif args.cmd == "threads":
            print(dev.command(f"THREADS {args.n}", ["@OK", "@ERR"]))
        elif args.cmd == "agc":
            print(dev.command(f"AGC {args.enable}", ["@OK", "@ERR"]))
        elif args.cmd == "mictest":
            dev.send(f"MIC_TEST {args.ms}")
            for line in dev.read_lines_until(["@TIME", "@ERR"], timeout=args.ms / 1000 + 60):
                print(line)
    finally:
        dev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

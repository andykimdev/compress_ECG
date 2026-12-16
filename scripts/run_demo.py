#!/usr/bin/env python3
"""
Race the Teacher, EchoNext-Mini, and the Student live in a browser tab.

Purpose:
- Load the three models and warm them up.
- Serve demo/index.html on this computer and open it.
- Run each model's turn when the page asks, and stream its count back.

Special Notes:
- The models take turns, so they never compete for the processor.
- EchoNext-Mini and the Student run in ONNX Runtime. The Teacher runs in PyTorch, because
  ONNX Runtime did not make it faster on the laptop the demo was built on.
- Install first: pip install -r requirements-teacher.txt, then scripts/download_weights.sh
"""

import argparse
import json
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import torch

from compress_ecg.baseline import DEFAULT_MINI_DIR, load_mini
from compress_ecg.profiling import synthetic_inputs
from compress_ecg.race import load_facts, onnx_reader, torch_reader, turn_counts
from compress_ecg.student import load_student
from compress_ecg.teacher import DEFAULT_PRETRAINED, build_teacher, restore_teacher

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "demo/index.html"
TEACHER = ROOT / "checkpoints/teacher/runs/soup6_lr1e-05_hlr0.0001_do0.5_tab_ema0.999_ev4_byshd/best.pt"
STUDENT = ROOT / "results/student/student_hlw0.25_s42/best_student.pt"
# Enough different ECGs that a model never reads the same one twice in a row.
ECGS = 64
WARMUP_READS = 3
PRACTICE_SECONDS = 0.5


def load_readers(args: argparse.Namespace, scratch: Path) -> dict[str, Callable[[], object]]:
    """Load the three models and return a function per model that reads one ECG."""
    # load_frozen_teacher is not used, because frozen weights ran about a third slower on an Apple M4 Pro.
    teacher = build_teacher(args.pretrained, use_tabular=True)
    if not args.public_teacher:
        restore_teacher(teacher, args.teacher)
    teacher.eval()
    mini = load_mini(args.mini_dir)
    student = load_student(args.student, mini_dir=args.mini_dir)
    ecgs = synthetic_inputs(ECGS)
    return {
        "teacher": torch_reader(teacher, *ecgs),
        "mini": onnx_reader(mini, *ecgs, scratch / "mini.onnx", threads=args.threads),
        "student": onnx_reader(student, *ecgs, scratch / "student.onnx", threads=args.threads),
    }


def practice(read: Callable[[], object], seconds: float) -> int:
    """Warm a model up and return about how many ECGs it will read in a turn."""
    for _ in range(WARMUP_READS):
        read()
    *_, (_, count) = turn_counts(read, PRACTICE_SECONDS)
    return round(count * seconds / PRACTICE_SECONDS)


def make_server(
    readers: dict[str, Callable[[], object]], racers: list[dict], *, seconds: float, port: int,
) -> ThreadingHTTPServer:
    """
    Build the demo's web server, reachable from this computer only.

    Args:
        readers: Model key to a function that reads one ECG.
        racers: What the page shows per model, in racing order, each with its key.
        seconds: Length of one turn.
        port: Port to listen on. 0 picks a free one.

    Returns:
        The server, not started yet. GET / is the page, GET /race.json describes the race, and
        GET /turns/<key> runs one turn and streams a JSON line per report.
    """
    running = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/race.json":
                self.reply(200, "application/json", json.dumps({"seconds": seconds, "racers": racers}).encode())
            elif self.path.removeprefix("/turns/") in readers:
                self.run_turn(readers[self.path.removeprefix("/turns/")])
            else:
                self.reply(404, "text/plain", b"Not found")

        def reply(self, status: int, content_type: str, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def run_turn(self, read: Callable[[], object]):
            # Two turns at once would share the processor and slow both counts.
            if not running.acquire(blocking=False):
                self.reply(409, "text/plain", b"Another turn is running")
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                for elapsed, count in turn_counts(read, seconds):
                    self.wfile.write(json.dumps({"elapsed": elapsed, "count": count}).encode() + b"\n")
            except (BrokenPipeError, ConnectionResetError):
                print("The page was closed or restarted, so this turn stopped early.")
            finally:
                running.release()

        def log_message(self, *args):
            """Keep the terminal quiet during a presentation."""

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> None:
    """
    Load the models, serve the page, and open it.

    Args:
        argv: Command line arguments without the program name. None reads them from sys.argv.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", type=Path, default=TEACHER, help="The final Teacher checkpoint")
    parser.add_argument("--public-teacher", action="store_true",
                        help="Use the public ECG-FM weights in the Teacher's design, which run at the same speed")
    parser.add_argument("--student", type=Path, default=STUDENT, help="The final Student checkpoint")
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED, help="The public ECG-FM checkpoint")
    parser.add_argument("--mini-dir", type=Path, default=DEFAULT_MINI_DIR)
    parser.add_argument("--seconds", type=float, default=10.0, help="Length of each model's turn")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads each model may use")
    parser.add_argument("--port", type=int, default=0, help="0 picks a free port")
    parser.add_argument("--no-browser", action="store_true", help="Serve the page without opening it")
    args = parser.parse_args(argv)
    if not args.public_teacher and not args.teacher.is_file():
        parser.error(f"No Teacher at {args.teacher}. Pass --teacher, or --public-teacher to use public weights")

    torch.set_num_threads(args.threads)
    print("Loading the models...")
    with TemporaryDirectory() as scratch:
        readers = load_readers(args, Path(scratch))
        facts = load_facts(ROOT / "results")
        racers = [
            {"key": key, **facts[key], "expected": practice(readers[key], args.seconds)} for key in facts
        ]
        server = make_server(readers, racers, seconds=args.seconds, port=args.port)
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Ready at {url}. Press Control+C to stop.")
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            server.server_close()


if __name__ == "__main__":
    main()

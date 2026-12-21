"""Edge server B console frontend: run the shared StreamingPipeline and
print stats / rep events to the terminal (optionally record mp4).

The streaming loop itself lives in server/pipeline.py -- the web dashboard
(server/app.py) runs the exact same code.

    python -m server.receiver --backend dml

The edge device's address comes from config.local.json (see
config.example.json), the EDGE_CONNECT environment variable, or --connect.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import setting  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="edge server B receiver (console)")
    ap.add_argument("--connect", default=setting("edge_connect", "tcp://127.0.0.1:5555"))
    ap.add_argument("--model", default="models/yolo11n-pose.onnx")
    ap.add_argument("--backend", default="dml", choices=["dml", "openvino", "cpu"])
    ap.add_argument("--clock-offset", type=float, default=None,
                    help="A-clock minus B-clock (s); omit = auto-estimate")
    ap.add_argument("--record", default="", help="optional annotated mp4 output")
    ap.add_argument("--stats-every", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop after N seconds (0=until Ctrl+C)")
    args = ap.parse_args()

    from server.pipeline import StreamingPipeline

    pipe = StreamingPipeline(args.connect, args.model, args.backend,
                             clock_offset=args.clock_offset,
                             stats_every=args.stats_every)
    if args.record:
        Path(args.record).parent.mkdir(parents=True, exist_ok=True)
        pipe.record_to(args.record)
    pipe.start()

    t0 = time.time()
    last_print = 0.0
    try:
        while pipe.is_alive():
            if args.duration and time.time() - t0 > args.duration:
                print("\n[server] duration reached")
                break
            time.sleep(0.2)   # fine-grained: duration accuracy vs stats cadence
            if time.time() - last_print >= args.stats_every:
                last_print = time.time()
                s = pipe.status()
                if s.frames == 0:
                    continue          # pipeline still connecting: skip the
                                     # misleading all-zeros line
                e2e = f"{s.e2e_p50_ms:5.0f} ms" if s.e2e_p50_ms else "  n/a"
                print(f"[server] rx {s.rx_fps:5.1f} fps  {s.kbps:7.1f} KB/s  "
                      f"loss {s.loss}  a_eff {s.a_eff_fps:5.1f} fps  "
                      f"infer p50 {s.infer_p50_ms:5.1f} / p95 {s.infer_p95_ms:5.1f} ms  "
                      f"e2e p50 {e2e}  reps={s.reps} (suppressed {s.suppressed}) "
                      f"mode={s.mode}", flush=True)
    except KeyboardInterrupt:
        print("\n[server] interrupted")
    finally:
        pipe.stop()
        pipe.join(timeout=5)
        if pipe.error is not None:   # died mid-run: say so, fail loudly (S4)
            print(f"[server] pipeline died: {pipe.error}", file=sys.stderr)
            sys.exit(1)
        s = pipe.status()
        print(f"[server] total reps: {s.reps} "
              f"(full {s.full_reps} / half {s.half_reps})")


if __name__ == "__main__":
    main()

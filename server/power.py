"""System power manager: one web click starts/stops the whole two-device
system -- the edge streamer (on the Raspberry Pi, via SSH) and the local
analysis pipeline.

The dashboard process itself stays featherweight when off: no ORT session,
no GPU memory, just this manager waiting for a click.

Where the edge device lives is machine-specific and NOT part of this repo:
it comes from config.local.json (see config.example.json) or from the PI_*
environment variables, resolved through common.config.

    python -m server.power status|on|off     # edge device only, no dashboard needed
"""

from __future__ import annotations

import subprocess
import threading

from common.config import setting
from server.pipeline import StreamingPipeline
from server.session import TrainingSession

NOT_CONFIGURED = ("未配置端侧设备：请把 config.example.json 复制为 config.local.json "
                  "并填写 pi_user / pi_host / pi_key（或设置同名大写环境变量）")

# NOTE the [.] trick in the pgrep/pkill patterns: a plain "edge_main" pattern
# also matches the ssh command's own remote shell cmdline, which can kill that
# shell mid-pkill and leak the real process (observed once).
_PREKILL = "pkill -f 'edge[.]edge_main'; sleep 0.5; echo K"
_STOP = ("pkill -f 'edge[.]edge_main'; sleep 1; "
         "pgrep -f 'edge[.]edge_main' >/dev/null && echo STILL || echo STOPPED")
_STATUS = "pgrep -f 'edge[.]edge_main' >/dev/null && echo RUNNING || echo STOPPED"


def edge_target() -> dict | None:
    """SSH target of the edge device; None when it is not configured."""
    user, host = setting("pi_user"), setting("pi_host")
    if not user or not host:
        return None
    return {"user": user, "host": host, "key": setting("pi_key"),
            "dir": setting("pi_dir", "edgefit")}


def _ssh(target: dict, cmd: str, timeout: int = 20) -> str:
    """Run a command on the edge device; returns the tail of its output."""
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=8"]
    if target.get("key"):
        argv += ["-i", target["key"]]
    argv += [f"{target['user']}@{target['host']}", cmd]
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or r.stderr).strip()[-200:]
    except (subprocess.TimeoutExpired, OSError) as e:
        return f"SSH_ERROR: {e}"


def edge_start(target: dict) -> str:
    """Start the remote streamer: RUNNING, FAILED, or an SSH error text.

    The pre-kill runs in its OWN ssh call: the start command's remote cmdline
    literally contains "edge.edge_main" (the nohup payload), so a pkill in the
    same command would kill its own shell mid-flight (rc=255, silent).  The
    pidfile makes the RUNNING verdict OUR process -- pgrep alone would happily
    report someone else's streamer that grabbed the port first.
    """
    _ssh(target, _PREKILL)   # guard against a stale / manually started streamer
    return _ssh(target, (
        f"cd ~/{target['dir']} && (nohup .venv/bin/python -u -m edge.edge_main "
        f"--mode event --source camera --bind tcp://0.0.0.0:5555 --keepalive 30 "
        f"> edge.log 2>&1 & echo $! > edge.pid) && sleep 2 && "
        f"(kill -0 $(cat edge.pid) 2>/dev/null && echo RUNNING || echo FAILED)"))


def edge_stop(target: dict) -> str:
    """Stop the remote streamer: STOPPED, STILL, or an SSH error text."""
    return _ssh(target, _STOP)


def edge_status(target: dict) -> str:
    return _ssh(target, _STATUS)


class PowerManager:
    def __init__(self, connect: str, model: str = "models/yolo11n-pose.onnx",
                 backend: str = "dml") -> None:
        self.connect, self.model, self.backend = connect, model, backend
        self._pipe_lock = threading.Lock()   # guards _pipe ONLY (fast; the
        # event loop takes it in /api/status and the WS loop -- it must never
        # be held across SSH)
        self._op_lock = threading.Lock()     # serializes on/off sequences
        self._pipe: StreamingPipeline | None = None
        self._zombie: StreamingPipeline | None = None
        # survives power cycles: a training plan outlives a stream pause
        self.session = TrainingSession()

    # ---------------------------------------------------------------- api --

    def pipeline(self) -> StreamingPipeline | None:
        with self._pipe_lock:
            return self._pipe

    def state(self) -> dict:
        pipe = self.pipeline()
        return {
            "power": "on" if pipe is not None else "off",
            "pipeline_alive": bool(pipe and pipe.is_alive()),
            "pipeline_error": str(pipe.error) if pipe and pipe.error else None,
        }

    def on(self) -> dict:
        with self._op_lock:
            pipe = self.pipeline()
            if pipe is not None and pipe.is_alive():
                return {"power": "on", "detail": "already on"}
            if pipe is not None or self._zombie is not None:
                # reap a zombie left by a timed-out off() (S1): two live
                # pipelines would both subscribe the stream and double-write
                # any recording
                z = self._zombie or pipe
                print("[power] reaping leftover pipeline thread ...", flush=True)
                z.stop()
                z.join(timeout=8)
                if z.is_alive():
                    return {"power": "off",
                            "detail": "previous pipeline thread stuck; retry in a moment"}
                self._zombie = None
            target = edge_target()
            if target is None:
                return {"power": "off", "detail": NOT_CONFIGURED}
            # slow SSH sequence runs WITHOUT _pipe_lock: readers on the event
            # loop must stay responsive during boot (B4)
            out = edge_start(target)
            if "RUNNING" not in out:
                return {"power": "off", "detail": f"edge failed to start: {out}"}
            new_pipe = StreamingPipeline(self.connect, self.model, self.backend,
                                         stats_every=1.0, session=self.session)
            if getattr(self, "record_path", ""):
                new_pipe.record_to(self.record_path)
            new_pipe.start()
            with self._pipe_lock:
                self._pipe = new_pipe
            return {"power": "on", "detail": "edge RUNNING, pipeline started"}

    def reset_stats(self) -> dict:
        pipe = self.pipeline()
        if pipe is None or not pipe.is_alive():
            return {"detail": "system is powered off"}
        pipe.request_reset()
        return {"detail": "reset requested"}

    def off(self) -> dict:
        with self._op_lock:
            with self._pipe_lock:
                pipe, self._pipe = self._pipe, None
            if pipe is not None:
                pipe.stop()
                pipe.join(timeout=5)   # frees the ORT session / GPU memory
                if pipe.is_alive():
                    # keep the reference so on() can reap it (S1)
                    self._zombie = pipe
                    print("[power] WARNING: pipeline thread did not exit in "
                          "5s (still holds ORT session)", flush=True)
            target = edge_target()
            out = edge_stop(target) if target else "not configured"
            return {"power": "off", "detail": f"pipeline stopped, edge {out}"}


if __name__ == "__main__":
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="edge-device power control")
    ap.add_argument("cmd", choices=["status", "on", "off"])
    cmd = ap.parse_args().cmd
    target = edge_target()
    if target is None:
        print(NOT_CONFIGURED)
        sys.exit(2)
    out = {"status": edge_status, "on": edge_start, "off": edge_stop}[cmd](target)
    print(out)
    sys.exit(0 if ("STOPPED" if cmd == "off" else "RUNNING") in out else 1)

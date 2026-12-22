"""Privacy-mask a dashboard screen recording before publishing it.

Everything inside the camera preview is pixelated, except two regions that
carry no private information:

  * the person inside the detector's own green box (padded a little);
  * the status text the server draws on the frame ("elbow ... REPS ..." plus
    the "mode:" badge) -- only ceiling is visible behind it.

The dashboard around the preview (counters, warnings, bandwidth chart) stays
sharp: it is the evidence the demo is meant to show.  A frame with no detected
person has its whole preview pixelated.

The preview moves whenever the page is scrolled, so its position is solved
for every frame.  The solid accent-green "开始训练" button in the right-hand
panel is always on screen and moves with the page; its offset from the
position it has at scroll 0 is the page offset (checked against the preview's
visible top edge on every frame where that edge is on screen).

    python scripts/mask_demo.py in.mp4 --webp out.webp [--preview-dir DIR]

The layout constants below are for a 2078x1080 capture of this dashboard.
They are validated against the recording and the script refuses to run if
they do not hold, rather than masking the wrong rectangle.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CHROME_H = 41                         # browser address bar: cropped from the output
STAGE_X0, STAGE_X1 = 12, 1693         # camera preview, horizontal extent
STAGE_TOP0 = 98                       # preview top edge at page scroll 0
STAGE_H = round((STAGE_X1 - STAGE_X0 + 1) * 9 / 16)
BTN_TOP0 = 784                        # "开始训练" button top edge at page scroll 0
BTN_X_RANGE = (1650, 2078)            # right-hand panel, where the button lives
HUD_RECT = (6, 10, 850, 116)          # relative to the preview's top-left corner
ACCENT_BGR = (138, 195, 76)           # the dashboard's accent colour
UNION_FRAMES = 4                      # sharp window = union over +-N frames


def _bgr(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = img.astype(np.int16)
    return s[..., 0], s[..., 1], s[..., 2]


def page_offset(frame: np.ndarray, fallback: int) -> tuple[int, bool]:
    """Page scroll offset from the plan button; (fallback, False) if not found
    (the button is dimmed while the system is powered off)."""
    b, g, r = _bgr(frame[CHROME_H:, BTN_X_RANGE[0]:BTN_X_RANGE[1]])
    m = ((abs(b - ACCENT_BGR[0]) < 45) & (abs(g - ACCENT_BGR[1]) < 45)
         & (abs(r - ACCENT_BGR[2]) < 45)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    best, best_area = None, 0
    for k in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[k])
        if 110 <= w <= 230 and 24 <= h <= 56 and area > 0.75 * w * h and area > best_area:
            best, best_area = y, area
    if best is None:
        return fallback, False
    return BTN_TOP0 - (best + CHROME_H), True


def stage_rect(offset: int, shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Visible part of the camera preview, in frame coordinates."""
    x0, x1 = STAGE_X0, min(STAGE_X1 + 1, shape[1])
    y0, y1 = max(STAGE_TOP0 - offset, CHROME_H), min(STAGE_TOP0 - offset + STAGE_H, shape[0])
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def visible_top(frame: np.ndarray) -> int | None:
    """First row below the address bar where the bright ceiling of the camera
    image starts (the page above the preview is dark)."""
    lum = frame[:, 60:1640].mean(axis=2).mean(axis=1)
    bright = lum > 85
    for y in range(CHROME_H, min(len(bright) - 8, 700)):
        if bright[y:y + 8].all():
            return y
    return None


def person_box(frame: np.ndarray, stage: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """Bounding box of the pure-green detection rectangle the server draws."""
    x0, y0, x1, y1 = stage
    b, g, r = _bgr(frame[y0:y1, x0:x1])
    m = ((g > 150) & (g - r > 90) & (g - b > 90)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if int(m.sum()) < 150:
        return None
    ys, xs = np.where(m > 0)
    return x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1


def hud_rect(frame: np.ndarray, offset: int) -> tuple[int, int, int, int] | None:
    """The status-text strip, but only where the server actually drew it."""
    hx0, hx1 = STAGE_X0 + HUD_RECT[0], STAGE_X0 + HUD_RECT[2]
    hy0, hy1 = max(STAGE_TOP0 - offset + HUD_RECT[1], CHROME_H), STAGE_TOP0 - offset + HUD_RECT[3]
    if hy1 <= hy0 + 4:
        return None                                     # scrolled under the address bar
    b, g, r = _bgr(frame[hy0:hy1, hx0:hx1])
    yellow = (r > 170) & (g > 170) & (b < 110) & (r - b > 110)
    if int(yellow.sum()) < 300:
        return None                                     # no status text on this frame
    return hx0, hy0, hx1, hy1


def analyse(path: Path) -> tuple[list[dict], float]:
    """Pass 1: solve the layout of every frame and validate it."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    info: list[dict] = []
    offset = 0
    unsolved_with_video = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        new_offset, solved = page_offset(frame, offset)
        if solved:
            offset = new_offset
        stage = stage_rect(offset, frame.shape)
        box = person_box(frame, stage) if stage else None
        hud = hud_rect(frame, offset) if stage else None
        if stage is not None:
            true_top = STAGE_TOP0 - offset
            top = visible_top(frame)
            if true_top > CHROME_H + 8:
                # the preview's top edge is on screen: it must be where the
                # button says it is, unless the preview is black (system off)
                dark = float(frame[stage[1]:stage[3], stage[0]:stage[2]].mean()) < 30
                if not dark and (top is None or abs(top - true_top) > 2):
                    sys.exit(f"layout mismatch in {path.name} frame {len(info)}: "
                             f"preview top expected {true_top}, found {top}")
            if box is not None and not (STAGE_X0 - 3 <= box[0] and box[2] <= STAGE_X1 + 4
                                        and true_top - 3 <= box[1]
                                        and box[3] <= true_top + STAGE_H + 3):
                sys.exit(f"person box outside the preview in {path.name} frame {len(info)}: {box}")
        if not solved and (box is not None or hud is not None):
            unsolved_with_video += 1
        info.append({"offset": offset, "solved": solved, "box": box, "hud": hud})
    cap.release()
    if not info:
        sys.exit(f"no frames in {path}")
    return info, fps


def render(frames_info: list[dict], path: Path, args, fps: float) -> list[np.ndarray]:
    """Pass 2: pixelate everything in the preview that is not explicitly kept."""
    step = max(1, round(fps / args.fps))
    out: list[np.ndarray] = []
    cap = cv2.VideoCapture(str(path))
    i = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        f = frames_info[i]
        stage = stage_rect(f["offset"], frame.shape)
        if stage is not None:
            x0, y0, x1, y1 = stage
            out_frame = frame.copy()
            # sharp window: union of the padded person boxes around this frame
            # (bridges single-frame detector dropouts without lagging behind)
            keep: list[tuple[int, int, int, int]] = []
            for j in range(max(0, i - UNION_FRAMES), min(len(frames_info), i + UNION_FRAMES + 1)):
                bx = frames_info[j]["box"]
                if bx is None:
                    continue
                w, h = bx[2] - bx[0], bx[3] - bx[1]
                px, py = int(args.pad_x * w) + 10, int(args.pad_y * h) + 10
                keep.append((bx[0] - px, bx[1] - py, bx[2] + px, bx[3] + py))
            if args.hud and f["hud"] is not None:
                keep.append(f["hud"])
            small = cv2.resize(frame[y0:y1, x0:x1],
                               (max(1, (x1 - x0) // args.block), max(1, (y1 - y0) // args.block)),
                               interpolation=cv2.INTER_AREA)
            out_frame[y0:y1, x0:x1] = cv2.resize(small, (x1 - x0, y1 - y0),
                                                 interpolation=cv2.INTER_NEAREST)
            for k in keep:                   # clip every kept rect to the preview
                a, b = max(k[0], x0), max(k[1], y0)
                c, d = min(k[2], x1), min(k[3], y1)
                if c > a and d > b:
                    out_frame[b:d, a:c] = frame[b:d, a:c]
            frame = out_frame
        frame = frame[CHROME_H:, :args.crop_right or frame.shape[1]]
        if frame.shape[1] != args.width:
            s = args.width / frame.shape[1]
            frame = cv2.resize(frame, (args.width, round(frame.shape[0] * s)),
                               interpolation=cv2.INTER_AREA)
        out.append(frame)
    cap.release()
    # the recorder leaves a black frame at the tail of some clips: it would
    # flash once per loop when the WebP plays in a README
    while len(out) > 1 and float(out[-1].mean()) < 8:
        out.pop()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", type=Path)
    ap.add_argument("--webp", type=Path, required=True, help="animated WebP to write")
    ap.add_argument("--block", type=int, default=56, help="mosaic block size in source pixels")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--crop-right", type=int, default=0,
                    help="keep only the left N source columns (0 = full width): "
                         "drops the right-hand panel when it is not what the clip shows")
    ap.add_argument("--quality", type=int, default=72)
    ap.add_argument("--pad-x", type=float, default=0.10)
    ap.add_argument("--pad-y", type=float, default=0.06)
    ap.add_argument("--no-hud", dest="hud", action="store_false",
                    help="pixelate the status text too")
    ap.add_argument("--preview-dir", type=Path, help="also write N before/after JPEGs here")
    ap.add_argument("--previews", type=int, default=6)
    args = ap.parse_args()

    info, fps = analyse(args.input)
    offsets = collections.Counter(f["offset"] for f in info)
    persons = sum(f["box"] is not None for f in info)
    print(f"{args.input.name}: {len(info)} frames @ {fps:.0f} fps | page offsets (px: frames) "
          f"{dict(sorted(offsets.items()))} | frames with a person: {persons}")
    unsolved = sum(not f["solved"] for f in info)
    if unsolved:
        print(f"  note: {unsolved} frames without the plan button (system off or dimmed); "
              f"layout held from the last solved frame")
    masked_only = sum(f["box"] is None and f["hud"] is not None for f in info)
    if masked_only:
        print(f"  note: {masked_only} frames show the camera image but no person box: "
              f"the whole preview is pixelated there")

    frames = render(info, args.input, args, fps)
    args.webp.parent.mkdir(parents=True, exist_ok=True)
    imgs = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    imgs[0].save(args.webp, save_all=True, append_images=imgs[1:],
                 duration=round(1000 / args.fps), loop=0, quality=args.quality, method=6)
    size = args.webp.stat().st_size / 1e6
    print(f"  -> {args.webp}  {imgs[0].size[0]}x{imgs[0].size[1]}, {len(imgs)} frames, "
          f"{size:.2f} MB, {len(imgs) / args.fps:.1f} s")

    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        stem = args.webp.stem
        # before/after pairs straight from the source (same sampling as the output)
        step = max(1, round(fps / args.fps))
        cap = cv2.VideoCapture(str(args.input))
        picks = sorted({round(k * (len(frames) - 1) / max(1, args.previews - 1))
                        for k in range(args.previews)})
        for n, k in enumerate(picks):
            cap.set(cv2.CAP_PROP_POS_FRAMES, k * step)
            ok, src = cap.read()
            if not ok:
                continue
            src = src[CHROME_H:, :args.crop_right or src.shape[1]]
            s = args.width / src.shape[1]
            src = cv2.resize(src, (args.width, round(src.shape[0] * s)),
                             interpolation=cv2.INTER_AREA)
            pair = np.vstack([src, np.full((6, args.width, 3), 255, np.uint8), frames[k]])
            cv2.imwrite(str(args.preview_dir / f"{stem}_{n}.jpg"), pair,
                        [cv2.IMWRITE_JPEG_QUALITY, 84])
        cap.release()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export the keyframes the AI animates between, plus a prompt for each clip.

usage: python3 keyframes.py ART_IMAGE OUT_DIR [--colours 7] [--w 480 --h 832]
Writes OUT_DIR/k00.png (line art) ... kNN.png (real art) and OUT_DIR/clips.json.
Keyframes are rendered at 2x the AI resolution; ComfyUI scales them down.
"""
import argparse, json, os
import numpy as np, cv2
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render  # noqa: E402

POUR = ("Top-down overhead shot of a sand art table. A real human hand holding a small metal spoon "
        "pours fine {colour} coloured sand onto the drawing, then a soft white fan brush sweeps the "
        "loose sand away so the {colour} sand stays only inside the outlined shapes. Static locked-off "
        "camera, the paper does not move, soft daylight, realistic sand grains, satisfying ASMR timelapse.")
FINAL = ("Top-down overhead shot of a sand art table. A real human hand sweeps a large soft brush across "
         "the whole sand painting, and the sand smoothly settles into the finished detailed painting. "
         "Static locked-off camera, the paper does not move, soft daylight, satisfying ASMR timelapse.")
NEGATIVE = ("camera movement, zoom, pan, shaky, blurry, distorted hands, extra fingers, deformed, text, "
            "watermark, logo, cartoon, low quality, flicker, color shift, morphing paper")


def colour_name(bgr):
    hsv = cv2.cvtColor(np.uint8([[bgr]]), cv2.COLOR_BGR2HSV)[0, 0].astype(int)
    h, s, v = hsv[0] * 2, hsv[1] / 255, hsv[2] / 255
    if v < 0.18: return "black"
    if s < 0.15: return "white" if v > 0.8 else ("light grey" if v > 0.55 else "dark grey")
    tone = "dark " if v < 0.42 else ("pale " if v > 0.85 and s < 0.45 else "")
    names = [(15, "red"), (40, "orange"), (65, "golden yellow"), (90, "lime green"), (160, "green"),
             (195, "teal"), (250, "blue"), (290, "purple"), (335, "magenta"), (361, "red")]
    base = next(n for lim, n in names if h < lim)
    if base in ("red", "orange") and s < 0.5 and v < 0.75: base = "brown"
    if base == "red" and s < 0.55 and v > 0.6: base = "pink"
    return tone + base


def export(art_path, out, colours=7, w=480, h=832, seed=1):
    rng = np.random.default_rng(seed)
    W, H = w * 2, h * 2
    os.makedirs(out, exist_ok=True)
    margin = int(W * 0.08)
    art = render.load_art(art_path, W - 2 * margin, int(H * 0.72))
    ah, aw = art.shape[:2]
    regions, line_a = render.analyse(art, colours, rng)
    # paper background, full frame
    pn = cv2.GaussianBlur(rng.random((H, W), dtype=np.float32), (0, 0), 1.4)
    fib = render.smooth_noise(rng, H, W, 90)
    paper = render.PAPER * (0.965 + 0.045 * pn[..., None] + 0.04 * fib[..., None])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    paper *= (1.05 - 0.14 * (((xx - W * 0.45) / W) ** 2 + ((yy - H * 0.4) / H) ** 2) * 2.4)[..., None]
    ax, ay = (W - aw) // 2, (H - ah) // 2
    A = (slice(ay, ay + ah), slice(ax, ax + aw))
    grain = cv2.GaussianBlur(rng.standard_normal((ah, aw)).astype(np.float32), (0, 0), 0.55)
    grain /= grain.std() + 1e-6
    sparkle = (rng.random((ah, aw)) > 0.995).astype(np.float32)

    def lines_on(img):
        return img * (1 - line_a[..., None]) + render.LINE * line_a[..., None]

    def save(i, area):
        f = paper.copy(); f[A] = area
        cv2.imwrite(os.path.join(out, f"k{i:02d}.png"), np.clip(f, 0, 255).astype(np.uint8))

    done = paper[A].copy()
    save(0, lines_on(done))
    clips = []
    for i, r in enumerate(regions, 1):
        m = r["mask"][..., None]
        tex = np.clip(r["tint"] * (1 + 0.11 * grain[..., None]) + 60 * sparkle[..., None], 0, 255)
        done = done * (1 - m) + tex * m
        save(i, lines_on(done))
        name = colour_name(r["col"])
        clips.append(dict(start=f"k{i-1:02d}.png", end=f"k{i:02d}.png", colour=name,
                          prompt=POUR.format(colour=name), negative=NEGATIVE))
    n = len(regions) + 1
    save(n, art.astype(np.float32))
    clips.append(dict(start=f"k{n-1:02d}.png", end=f"k{n:02d}.png", colour="final",
                      prompt=FINAL, negative=NEGATIVE))
    json.dump(dict(width=w, height=h, clips=clips), open(os.path.join(out, "clips.json"), "w"), indent=2)
    return clips


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("art"); ap.add_argument("out")
    ap.add_argument("--colours", type=int, default=7)
    ap.add_argument("--w", type=int, default=480); ap.add_argument("--h", type=int, default=832)
    a = ap.parse_args()
    for c in export(a.art, a.out, a.colours, a.w, a.h):
        print(c["start"], "->", c["end"], c["colour"])

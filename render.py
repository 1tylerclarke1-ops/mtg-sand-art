#!/usr/bin/env python3
"""Sand-art reveal renderer (v2: height-field sand, tools, jars, camera).

usage: python3 render.py ART_IMAGE "Card Name" out.mp4 [--artist "Name"] [--secs 45]
"""
import argparse, glob, os, subprocess, wave
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
VW, VH, FPS = 1080, 1920, 30
PAPER = np.array([186, 232, 242], np.float32)   # cream, BGR
TABLE = np.array([38, 30, 26], np.float32)      # dark table, BGR
LINE = np.array([38, 32, 30], np.float32)


_FP = {}


def font(names, size):
    key = tuple(names)
    if key in _FP:
        return ImageFont.truetype(_FP[key], size) if _FP[key] else ImageFont.load_default(size)
    _FP[key] = None
    for n in names:
        for p in [os.path.join(HERE, "fonts", n)] + glob.glob(f"/usr/share/**/{n}", recursive=True):
            if os.path.exists(p):
                _FP[key] = p
                return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


F_TITLE = ["texgyrebonum-bold.otf", "DejaVuSerif-Bold.ttf"]
F_UI = ["Poppins-Bold.ttf", "DejaVuSans-Bold.ttf"]


def ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def smooth_noise(rng, h, w, cell):
    n = rng.random((h // cell + 3, w // cell + 3), dtype=np.float32)
    return cv2.resize(n, (w + 2 * cell, h + 2 * cell), interpolation=cv2.INTER_CUBIC)[cell:cell + h, cell:cell + w]


# ------------------------------------------------------------------ analysis
def load_art(path, box_w, box_h):
    art = cv2.imread(path)
    g = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY)
    keep = (g < 245) & (g > 10)
    r = np.where(keep.mean(1) > 0.5)[0]; c = np.where(keep.mean(0) > 0.5)[0]
    art = art[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    s = min(box_w / art.shape[1], box_h / art.shape[0])
    w, h = int(art.shape[1] * s) // 2 * 2, int(art.shape[0] * s) // 2 * 2
    art = cv2.resize(art, (w, h), interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA)
    if s > 1.15:  # gentle unsharp after upscaling
        bl = cv2.GaussianBlur(art, (0, 0), 1.6)
        art = cv2.addWeighted(art, 1.5, bl, -0.5, 0)
    return art


def xdog_lines(art, s=2.2, eps=-0.010):
    g = cv2.cvtColor(art, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    g = cv2.bilateralFilter(g, 9, 0.08, 6)
    d = cv2.GaussianBlur(g, (0, 0), s) - 0.985 * cv2.GaussianBlur(g, (0, 0), s * 1.6)
    e = (d < eps).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(e, connectivity=8)
    big = np.where(st[:, cv2.CC_STAT_AREA] >= 60)[0]
    l = np.isin(cc, big[big > 0]).astype(np.float32)
    return np.clip(cv2.GaussianBlur(l, (0, 0), 0.7) * 1.3, 0, 1)


def analyse(art, k, rng):
    h, w = art.shape[:2]
    sw = 260
    small = cv2.resize(art, (sw, int(h * sw / w)), interpolation=cv2.INTER_AREA)
    flat = cv2.pyrMeanShiftFiltering(small, 6, 24)
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    cv2.setRNGSeed(int(rng.integers(1 << 30)))
    _, labels, _ = cv2.kmeans(lab, k, None, (3, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
    labels = cv2.medianBlur(labels.reshape(flat.shape[:2]).astype(np.uint8), 5)
    labels = cv2.resize(labels, (w, h), interpolation=cv2.INTER_NEAREST)
    for _ in range(2):
        labels = cv2.medianBlur(labels, 9)
    soft = cv2.GaussianBlur(art, (0, 0), 4).astype(np.float32)
    regions = []
    for c in range(k):
        m = labels == c
        if m.sum() < labels.size // 200:
            continue
        col = art[m].mean(0)
        hsv = cv2.cvtColor(col.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(int)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.3, 0, 255)
        col = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).reshape(3).astype(np.float32)
        regions.append(dict(mask=m, col=col, tint=soft * 0.6 + col * 0.4))
    kept = np.zeros(labels.shape, bool)
    for r in regions: kept |= r["mask"]
    if (~kept).any():
        idxmap = np.zeros(labels.shape, np.uint8)
        for i, r in enumerate(regions): idxmap[r["mask"]] = i
        _, near = cv2.distanceTransformWithLabels((~kept).astype(np.uint8), cv2.DIST_L2, 5,
                                                  labelType=cv2.DIST_LABEL_PIXEL)
        zy, zx = np.nonzero(kept)
        fill = idxmap[zy[near[~kept] - 1], zx[near[~kept] - 1]]
        ys, xs = np.nonzero(~kept)
        for i, r in enumerate(regions):
            sel = fill == i
            r["mask"][ys[sel], xs[sel]] = True
    for r in regions: r["area"] = int(r["mask"].sum())
    regions.sort(key=lambda r: r["area"])
    return regions, xdog_lines(art)


# ------------------------------------------------------------------ sprites (RGBA float, drawn 3x then reduced)
def rgba_from(draw_fn, w, h, sc=3):
    im = Image.new("RGBA", (w * sc, h * sc), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(im), sc)
    im = im.resize((w, h), Image.LANCZOS)
    a = np.array(im).astype(np.float32)
    return np.dstack([a[..., 2], a[..., 1], a[..., 0], a[..., 3] / 255])  # BGRA


def make_brush(rng):
    W, H = 520, 200
    def d(dr, s):
        # handle (wood) going right, ferrule, fan of bristles on the left
        dr.rounded_rectangle([250 * s, 86 * s, 515 * s, 114 * s], radius=14 * s, fill=(196, 40, 110, 255))
        dr.rounded_rectangle([250 * s, 88 * s, 515 * s, 96 * s], radius=6 * s, fill=(232, 120, 170, 255))
        dr.polygon([(190 * s, 74 * s), (255 * s, 84 * s), (255 * s, 116 * s), (190 * s, 126 * s)], fill=(170, 170, 178, 255))
        dr.line([(190 * s, 80 * s), (255 * s, 88 * s)], fill=(235, 235, 240, 255), width=3 * s)
        for i in range(140):
            t = i / 139
            yy = (8 + t * 184) * s
            x0 = (192 + rng.uniform(-4, 4)) * s
            x1 = (14 + abs(t - 0.5) * 70 + rng.uniform(-8, 8)) * s
            c = int(rng.uniform(215, 250))
            dr.line([(x0, (82 + t * 36) * s), (x1, yy)], fill=(c, c - 8, c - 25, 255), width=int(2 * s))
    return rgba_from(d, W, H)


def make_spoon(col):
    W, H = 360, 200
    b, g, r = [int(v) for v in col]
    def d(dr, s):
        dr.rounded_rectangle([150 * s, 60 * s, 350 * s, 78 * s], radius=9 * s, fill=(150, 150, 160, 255))
        dr.line([(160 * s, 63 * s), (345 * s, 63 * s)], fill=(235, 235, 245, 255), width=3 * s)
        dr.ellipse([10 * s, 40 * s, 175 * s, 150 * s], fill=(175, 175, 185, 255))
        dr.ellipse([22 * s, 50 * s, 163 * s, 140 * s], fill=(r, g, b, 255))
        dr.ellipse([30 * s, 56 * s, 120 * s, 100 * s], fill=(min(r + 35, 255), min(g + 35, 255), min(b + 35, 255), 255))
        dr.arc([10 * s, 40 * s, 175 * s, 150 * s], 200, 320, fill=(250, 250, 255, 255), width=4 * s)
    return rgba_from(d, W, H)


def rotate_sprite(sp, deg):
    h, w = sp.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(sp, M, (nw, nh), flags=cv2.INTER_LINEAR)


def paste(frame, sp, cx, cy, shadow=True, lift=26):
    h, w = sp.shape[:2]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    def blend(img, a, x, y, col=None):
        X0, Y0 = max(x, 0), max(y, 0)
        X1, Y1 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
        if X1 <= X0 or Y1 <= Y0: return
        aa = a[Y0 - y:Y1 - y, X0 - x:X1 - x, None]
        src = col if col is not None else img[Y0 - y:Y1 - y, X0 - x:X1 - x]
        frame[Y0:Y1, X0:X1] = frame[Y0:Y1, X0:X1] * (1 - aa) + src * aa
    if shadow:
        sa = cv2.GaussianBlur(sp[..., 3], (0, 0), 9) * 0.45
        blend(None, sa, x0 + lift, y0 + lift, col=np.array([20, 18, 16], np.float32))
    blend(sp[..., :3], sp[..., 3], x0, y0)


# ------------------------------------------------------------------ text helpers
def fit_font(text, names, size, max_w):
    f = font(names, size)
    while f.getlength(text) > max_w and size > 18:
        size -= 2; f = font(names, size)
    return f


def text_layer(w, h, items):
    """items: list of (text, fontnames, size, (x or 'c'), y, rgb, stroke). returns BGRA float"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for text, fn, size, x, y, rgb, stroke in items:
        f = fit_font(text, fn, size, w - 80)
        tw = f.getlength(text)
        xx = (w - tw) / 2 if x == "c" else x
        d.text((xx, y), text, font=f, fill=rgb + (255,), stroke_width=stroke, stroke_fill=(15, 15, 15, 255))
    a = np.array(im).astype(np.float32)
    return np.dstack([a[..., 2], a[..., 1], a[..., 0], a[..., 3] / 255])


def put_layer(frame, layer, x, y, alpha=1.0):
    h, w = layer.shape[:2]
    a = layer[..., 3:4] * alpha
    frame[y:y + h, x:x + w] = frame[y:y + h, x:x + w] * (1 - a) + layer[..., :3] * a


def build_plate(w, h, name):
    im = Image.new("RGB", (w, h), (24, 22, 26))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([4, 4, w - 5, h - 5], radius=20, outline=(196, 160, 92), width=6)
    d.rounded_rectangle([15, 15, w - 16, h - 16], radius=14, outline=(110, 88, 52), width=2)
    f = fit_font(name, F_TITLE, 84, w - 80)
    tw = f.getlength(name); bb = f.getbbox(name)
    ty = (h - (bb[3] - bb[1])) // 2 - bb[1]
    d.text(((w - tw) / 2 + 3, ty + 3), name, font=f, fill=(0, 0, 0))
    d.text(((w - tw) / 2, ty), name, font=f, fill=(244, 226, 180))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR).astype(np.float32)


def build_cover(w, h, rng):
    base = np.array([140, 190, 214], np.float32)
    n = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 1.2)
    fib = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), sigmaX=8, sigmaY=0.7)
    plain = np.clip(base * (0.93 + 0.08 * n[..., None] + 0.08 * fib[..., None]), 0, 255)
    im = Image.fromarray(cv2.cvtColor(plain.astype(np.uint8), cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    t = "WHAT CARD IS THIS?"
    f = fit_font(t, F_UI, 58, w - 120)
    tw = f.getlength(t); bb = f.getbbox(t)
    d.text(((w - tw) / 2, (h - (bb[3] - bb[1])) / 2 - bb[1]), t, font=f, fill=(92, 62, 38))
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR).astype(np.float32), plain


# ------------------------------------------------------------------ main render
def render(args):
    rng = np.random.default_rng(args.seed)
    BOX_W, BOX_H = 960, 860
    art = load_art(args.art, BOX_W, BOX_H)
    ah, aw = art.shape[:2]
    regions, line_a = analyse(art, args.colours, rng)
    n_st = len(regions)

    TOP = 250                                    # jar shelf height
    ax = (VW - aw) // 2
    ay = TOP + 150 + (BOX_H - ah) // 2
    pw, ph = 860, 170
    px, py = (VW - pw) // 2, TOP + 150 + BOX_H + 45
    A = (slice(ay, ay + ah), slice(ax, ax + aw))

    # ---------- static background: table, paper sheet, jars
    bg = np.empty((VH, VW, 3), np.float32); bg[:] = TABLE
    pn = cv2.GaussianBlur(rng.random((VH, VW), dtype=np.float32), (0, 0), 1.4)
    fib = smooth_noise(rng, VH, VW, 90)
    paper = PAPER * (0.965 + 0.045 * pn[..., None] + 0.04 * fib[..., None])
    sheet = np.zeros((VH, VW), np.float32); sheet[TOP + 20:, 20:VW - 20] = 1
    sheet = cv2.GaussianBlur(sheet, (0, 0), 1.2)
    shadow = cv2.GaussianBlur(np.roll(sheet, 14, 0), (0, 0), 14) * 0.55
    bg = bg * (1 - shadow[..., None])
    bg = bg * (1 - sheet[..., None]) + paper * sheet[..., None]
    yy, xx = np.mgrid[0:VH, 0:VW].astype(np.float32)
    light = 1.06 - 0.16 * (((xx - VW * 0.42) / VW) ** 2 + ((yy - VH * 0.38) / VH) ** 2) * 2.4
    bg *= light[..., None]
    # jars
    nj = max(n_st, 4)
    jw = VW / nj
    for i in range(nj):
        col = regions[i % n_st]["col"]
        cx = int(jw * (i + 0.5)); r = int(jw * 0.40)
        x0, x1 = cx - r, cx + r
        g = 0.85 + 0.3 * rng.random((200, x1 - x0), dtype=np.float32)
        bg[0:200, x0:x1] = np.clip(col * g[..., None], 0, 255)
        cv2.ellipse(bg, (cx, 200), (r, 24), 0, 0, 180, tuple(float(v) * 0.75 for v in col), -1, cv2.LINE_AA)
        glass = np.zeros((VH, VW), np.float32)
        cv2.ellipse(glass, (cx, 214), (r + 6, 30), 0, 0, 180, 1.0, 8, cv2.LINE_AA)
        cv2.line(glass, (x0 + 10, 0), (x0 + 10, 200), 0.9, 6, cv2.LINE_AA)
        cv2.line(glass, (x1 - 14, 0), (x1 - 14, 190), 0.5, 3, cv2.LINE_AA)
        glass = cv2.GaussianBlur(glass, (0, 0), 1.5)
        bg = bg * (1 - glass[..., None] * 0.6) + 245 * glass[..., None] * 0.6

    # ---------- layers
    grain = cv2.GaussianBlur(rng.standard_normal((ah, aw)).astype(np.float32), (0, 0), 0.55)
    grain = grain / (grain.std() + 1e-6)
    sparkle = (rng.random((ah, aw)) > 0.995).astype(np.float32)
    bign = smooth_noise(rng, ah, aw, 36)
    lumps = smooth_noise(rng, ah, aw, 11)
    gy, gx = np.mgrid[0:ah, 0:aw].astype(np.float32)
    done = bg[A].copy()                       # what the art area shows when no loose sand
    plate = build_plate(pw, ph, args.name)
    cover, cover_plain = build_cover(pw, ph, rng)
    brush0 = make_brush(rng)
    hook = text_layer(VW, 120, [("Guess the card...", F_UI, 74, "c", 10, (255, 255, 255), 6)])

    target = args.secs
    fixed = 1.5 + 2.6 + 3.2 + 2.0 + 3.0
    stage_secs = max(2.8, (target - fixed) / max(n_st, 1))

    # ---------- camera + output
    total_est = target
    ff = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{VW}x{VH}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                           "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p", "_video.mp4"],
                          stdin=subprocess.PIPE)
    shake = [smooth_noise(rng, 4, int(total_est * FPS) + 400, 40)[1] for _ in range(2)]
    events, nf = [], [0]
    acx, acy = ax + aw / 2, ay + ah / 2

    def emit(f):
        i = nf[0]; t = i / FPS
        z = 1.0 + 0.045 * min(t / total_est, 1.0)
        j = min(i, len(shake[0]) - 1)
        dx, dy = (shake[0][j] - 0.5) * 7, (shake[1][j] - 0.5) * 7
        M = np.float32([[z, 0, (1 - z) * acx + dx], [0, z, (1 - z) * acy + dy]])
        out = cv2.warpAffine(np.clip(f, 0, 255).astype(np.uint8), M, (VW, VH),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        ff.stdin.write(out.tobytes()); nf[0] += 1

    def compose(art_area, hook_on=True, plate_img=None):
        f = bg.copy()
        f[A] = art_area.astype(np.float32, copy=False)
        f[py:py + ph, px:px + pw] = cover if plate_img is None else plate_img
        if hook_on:
            put_layer(f, hook, 0, TOP + 40)
        return f

    def lines_on(img, hide=None, k=1.0):
        la = line_a * k if hide is None else line_a * k * (1 - hide)
        return img * (1 - la[..., None]) + LINE * la[..., None]

    def shade(H):
        Hs = cv2.GaussianBlur(H.astype(np.float32), (0, 0), 1.6)
        sx = cv2.Sobel(Hs, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(Hs, cv2.CV_32F, 0, 1, ksize=3)
        return np.clip(1.0 - 2.6 * (sx * 0.7 + sy * 0.7), 0.5, 1.45)

    artf = art.astype(np.float32)
    if not getattr(args, "ending_only", False):
        # intro
        for _ in range(int(FPS * 1.5)):
            emit(compose(lines_on(done)))

        S = int(FPS * stage_secs)
        for si, r in enumerate(regions):
            m = r["mask"]; mf = m.astype(np.float32)
            tex = np.clip(r["tint"] * (1 + 0.11 * grain[..., None]) + 60 * sparkle[..., None], 0, 255)
            loose_tex = np.clip(r["col"] * (1 + 0.16 * grain[..., None]) + 70 * sparkle[..., None], 0, 255)
            spoon = make_spoon(r["col"])
            # spill zone around the region
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (57, 57))
            near = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), k).astype(np.float32), (0, 0), 6)
            spill = np.maximum(np.clip((near + (bign - 0.5) * 0.9 - 0.35) * 4, 0, 1), mf)
            # pour path: grid points in spill, greedy nearest-neighbour tour
            area = spill.sum()
            step = max(26, int(np.sqrt(area / 70)))
            pts = [(x, y) for y in range(step // 2, ah, step) for x in range(step // 2, aw, step) if spill[y, x] > 0.5]
            if not pts:
                pts = [(aw // 2, ah // 2)]
            pts = np.array(pts, np.float32)
            order = [int(np.argmin(pts[:, 0] + pts[:, 1]))]
            left = set(range(len(pts))) - {order[0]}
            while left:
                li = np.array(sorted(left))
                d = np.hypot(*(pts[li] - pts[order[-1]]).T)
                nx = int(li[np.argmin(d)]); order.append(nx); left.remove(nx)
            path = pts[order]
            seg = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))] if len(path) > 1 else np.array([0.0])
            rad = step * 0.95
            H = np.zeros((ah, aw), np.float32)
            ang = rng.uniform(0, 2 * np.pi); ca, sa = np.cos(ang), np.sin(ang)
            proj = (gx - aw / 2) * ca + (gy - ah / 2) * sa + (bign - 0.5) * 140 + (lumps - 0.5) * 30
            sp_ = proj[spill > 0.3]
            p0, p1 = sp_.min() - 60, sp_.max() + 60
            brush = rotate_sprite(brush0, -np.degrees(ang) + 180)
            residue = (rng.random((ah, aw)) > 0.9975) & ~m
            t0 = nf[0] / FPS
            events += [(t0, t0 + stage_secs * 0.5, "pour"), (t0 + stage_secs * 0.5, t0 + stage_secs * 0.9, "brush")]
            prev_pos = path[0]
            for i in range(S):
                t = i / (S - 1)
                pour_t = min(t / 0.5, 1.0)
                pos = prev_pos
                if t <= 0.5:
                    # move spoon along tour, deposit sand along the swept segment
                    L = pour_t * seg[-1]
                    j = int(np.clip(np.searchsorted(seg, L) - 1, 0, len(path) - 1))
                    fr = 0 if j + 1 >= len(path) else (L - seg[j]) / max(seg[j + 1] - seg[j], 1e-6)
                    pos = path[j] if j + 1 >= len(path) else path[j] + (path[j + 1] - path[j]) * fr
                    for q in np.linspace(0, 1, 4):
                        c = prev_pos + (pos - prev_pos) * q
                        x0, x1 = int(max(c[0] - 2 * rad, 0)), int(min(c[0] + 2 * rad, aw))
                        y0, y1 = int(max(c[1] - 2 * rad, 0)), int(min(c[1] + 2 * rad, ah))
                        if x1 > x0 and y1 > y0:
                            d2 = ((gx[y0:y1, x0:x1] - c[0]) ** 2 + (gy[y0:y1, x0:x1] - c[1]) ** 2) / (rad * rad)
                            H[y0:y1, x0:x1] += 0.22 * np.exp(-d2 * 1.6) * (0.75 + 0.5 * bign[y0:y1, x0:x1])
                    prev_pos = pos
                    if t > 0.42:  # make sure nothing in the spill zone is left bare
                        H = np.maximum(H, spill * 0.55 * ss((t - 0.42) / 0.08))
                    H = cv2.GaussianBlur(H, (0, 0), 1.1) if i % 3 == 0 else H
                H = H.astype(np.float32, copy=False)
                front = None
                if t > 0.5:
                    ft = ss((t - 0.5) / 0.4)
                    front = p0 + (p1 - p0) * ft
                    behind = proj < front
                    out = behind & ~m
                    H[out] = 0
                    ins = behind & m
                    H[ins] = H[ins] * 0.82 + 0.28 * 0.18
                    ahead = np.exp(-((proj - front - 18) / 16) ** 2) * (H > 0.05)
                    H += ahead * 0.10
                cover_a = ss(H / 0.12)
                Hd = H * (0.7 + 0.6 * lumps)
                sett = (ss((front - proj) / 12) * mf) if front is not None else 0 * H
                colour = loose_tex * (1 - sett[..., None]) + tex * sett[..., None]
                light = shade(Hd) * (1 - sett) + sett
                img = done * (1 - cover_a[..., None]) + colour * light[..., None] * cover_a[..., None]
                pile = np.clip(cover_a - sett, 0, 1)
                img = lines_on(img, hide=pile)
                f = compose(img)
                # tools
                if t <= 0.52:
                    sx_, sy_ = ax + pos[0], ay + pos[1]
                    # falling grains from spoon lip to paper
                    lipx, lipy = sx_ - 40, sy_ - 70
                    nfall = 70
                    fy = rng.random(nfall) * (sy_ - lipy) + lipy
                    fx = lipx + (fy - lipy) / (sy_ - lipy + 1e-6) * 40 + rng.normal(0, 3, nfall)
                    gcol = r["col"] * 0.9
                    for k_ in range(nfall):
                        cv2.circle(f, (int(fx[k_]), int(fy[k_])), 2, tuple(float(v) for v in gcol), -1, cv2.LINE_AA)
                    paste(f, spoon, sx_ + 85, sy_ - 115, lift=40)
                if front is not None and t < 0.93:
                    # brush rides the sweep front and wiggles along it
                    wig = np.sin(t * 40) * 0.35
                    along = np.array([-sa, ca])
                    cpos = np.array([aw / 2, ah / 2]) + np.array([ca, sa]) * (front + 30) + along * wig * max(aw, ah) * 0.8
                    cpos = np.clip(cpos, [40, 40], [aw - 40, ah - 40])
                    paste(f, brush, ax + cpos[0], ay + cpos[1], lift=18)
                emit(f)
            layer = ss(H / 0.12)
            done = done * (1 - mf[..., None]) + tex * mf[..., None]
            done[residue] = tex[residue] * 0.95

        # ---------- final sweep: sand -> real art, with big brush
        t0 = nf[0] / FPS; events.append((t0, t0 + 2.2, "whoosh"))
        big = rotate_sprite(cv2.resize(brush0, None, fx=1.5, fy=1.5), 200)
        n = int(FPS * 2.6)
        artf = art.astype(np.float32)
        for i in range(n):
            t = ss(i / (n - 1))
            pos = (gx / aw * 0.75 + gy / ah * 0.25) + (bign - 0.5) * 0.15
            w = ss((t * 1.35 - pos) * 7)
            img = lines_on(done, k=1 - t) * (1 - w[..., None]) + artf * w[..., None]
            f = compose(img)
            if 0.02 < t < 0.98:
                bx = ax + aw * (t * 1.35 - 0.1)
                by = ay + ah * 0.5 + np.sin(t * 25) * ah * 0.35
                paste(f, big, bx, by, lift=24)
            emit(f)

    # ---------- countdown
    for i in range(int(FPS * 3.2)):
        sec = 3 - int(i / FPS)
        if sec < 1: sec = 1
        f = compose(artf)
        lay = text_layer(VW, 110, [("Comment your guess!", F_UI, 60, "c", 10, (255, 220, 120), 6)])
        put_layer(f, lay, 0, py - 135 if py - 135 > ay + ah else py + ph + 20)
        num = text_layer(240, 240, [(str(sec), F_UI, 200, "c", 0, (255, 255, 255), 10)])
        ph_ = (i % FPS) / FPS
        put_layer(f, num, VW // 2 - 120, ay + ah // 2 - 120, alpha=float(1 - ph_ * 0.6))
        emit(f)

    # ---------- peel
    t0 = nf[0] / FPS; events.append((t0, t0 + 2.0, "peel"))
    qy, qx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    an = np.deg2rad(-25); nx_, ny_ = np.cos(an), np.sin(an)
    pq = qx * nx_ + qy * ny_
    ext = 70; bh, bw = ph + 2 * ext, pw + 2 * ext
    by_, bx_ = np.mgrid[0:bh, 0:bw].astype(np.float32); by_ -= ext; bx_ -= ext
    pb = bx_ * nx_ + by_ * ny_
    back = cover_plain * 0.85 + 20
    credit = text_layer(VW, 70, [(f"Art by {args.artist}", F_UI, 34, "c", 8, (90, 70, 50), 0)]) if args.artist else None
    end_txt = text_layer(VW, 110, [("Follow for a new card every day", F_UI, 52, "c", 10, (255, 255, 255), 6)])
    n = int(FPS * 2.0)
    for i in range(n + int(FPS * 3.0)):
        t = ss(min(i / (n - 1), 1.0))
        d = pq.min() - 5 + (pq.max() - pq.min() + 200) * t
        f = compose(artf, hook_on=i <= n + 20, plate_img=plate)
        reg = bg[py - ext:py - ext + bh, px - ext:px - ext + bw].copy()
        inner = reg[ext:ext + ph, ext:ext + pw]
        inner[:] = np.where((pq >= d)[..., None], cover, plate)
        off = pb - d
        rx = (bx_ - 2 * off * nx_).astype(np.float32); ry = (by_ - 2 * off * ny_).astype(np.float32)
        on = (off >= 0) & (rx >= 0) & (rx < pw - 1) & (ry >= 0) & (ry < ph - 1)
        if t < 0.999 and on.any():
            sh = cv2.GaussianBlur(on.astype(np.float32), (0, 0), 9)
            sh = cv2.warpAffine(sh, np.float32([[1, 0, 8], [0, 1, 10]]), (bw, bh)) * 0.35
            reg *= (1 - sh[..., None])
            flap = cv2.remap(back, rx, ry, cv2.INTER_LINEAR)
            flap *= (0.70 + 0.45 * np.sqrt(np.clip(off / 120, 0, 1)))[..., None]
            reg = np.where(on[..., None], flap, reg)
        f[py - ext:py - ext + bh, px - ext:px - ext + bw] = reg
        if credit is not None and i > n:
            put_layer(f, credit, 0, py + ph + 14, alpha=float(min((i - n) / 15, 1)))
        if i > n + 20:
            put_layer(f, end_txt, 0, TOP + 40, alpha=float(min((i - n - 20) / 15, 1)))
        emit(f)

    ff.stdin.close(); ff.wait()
    dur = nf[0] / FPS
    make_audio(events, dur, rng)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", "_video.mp4", "-i", "_audio.wav",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", args.out], check=True)
    for p in ("_video.mp4", "_audio.wav"):
        os.remove(p)
    print(f"wrote {args.out}: {dur:.1f}s, {n_st} colour stages")
    return dur


# ------------------------------------------------------------------ audio
def load_samples(kind, sr):
    """Optional real recordings: sfx/<kind>*.wav (e.g. CC0 clips from freesound.org)."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly
    out = []
    for p in sorted(glob.glob(os.path.join(HERE, "sfx", f"{kind}*.wav"))):
        r, x = wavfile.read(p)
        x = x.astype(np.float32)
        if x.ndim > 1: x = x.mean(1)
        x /= (np.abs(x).max() + 1e-6)
        if r != sr: x = resample_poly(x, sr, r).astype(np.float32)
        out.append(x)
    return out


def make_audio(events, dur, rng, sr=44100):
    from scipy.signal import lfilter
    lp = lambda x, a: lfilter([a], [1, a - 1], x).astype(np.float32)
    n = int(dur * sr) + sr
    out = np.zeros(n, np.float32)
    cache = {}
    for (s, e, kind) in events:
        i0, i1 = int(s * sr), min(int(e * sr), n)
        L = i1 - i0
        if L <= 0: continue
        tt = np.linspace(0, 1, L, dtype=np.float32)
        env = np.clip(np.sin(np.pi * tt), 0, 1) ** 0.5
        if kind not in cache: cache[kind] = load_samples(kind, sr)
        smp = cache[kind]
        if smp:
            x = smp[int(rng.integers(len(smp)))]
            x = np.tile(x, L // len(x) + 1)[:L] * 0.8
        else:
            wn = rng.standard_normal(L).astype(np.float32)
            if kind == "pour":
                x = (wn - lp(wn, 0.12)) * 0.16
                x += (rng.random(L) > 0.998) * rng.standard_normal(L).astype(np.float32) * 0.5
                x *= 0.7 + 0.3 * lp(rng.standard_normal(L).astype(np.float32), 0.0005) * 20
            elif kind == "brush":
                strokes = 0.5 + 0.5 * np.sin(2 * np.pi * 6.4 * tt * (e - s)) ** 2
                x = (lp(wn, 0.10) - lp(wn, 0.01)) * strokes * 0.9
            elif kind == "whoosh":
                x = (lp(wn, 0.05) - lp(wn, 0.004)) * 1.1
            else:
                x = (rng.random(L) > 0.97).astype(np.float32) * rng.standard_normal(L).astype(np.float32) * 0.5 + lp(wn, 0.25) * 0.10
                env = np.clip(tt * 1.4, 0, 1) * (tt < 0.8)
        out[i0:i1] += x * env
    out = np.nan_to_num(out)
    out = np.clip(out / (np.abs(out).max() + 1e-6) * 0.7, -1, 1)
    with wave.open("_audio.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes((out * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("art"); ap.add_argument("name"); ap.add_argument("out")
    ap.add_argument("--artist", default="")
    ap.add_argument("--colours", type=int, default=7)
    ap.add_argument("--secs", type=float, default=45)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ending-only", dest="ending_only", action="store_true",
                    help="only the countdown + sticker peel (for joining onto AI clips)")
    render(ap.parse_args())

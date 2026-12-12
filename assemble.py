#!/usr/bin/env python3
"""Join the AI clips into the final reel: 30fps smoothing, upscale to 1080x1920, hook text,
sand audio, then cross-fade into the countdown + sticker-peel ending.

usage: python3 assemble.py CARD_DIR ART "Card Name" --artist "Name"
CARD_DIR must contain clips/c00.mp4, c01.mp4, ... Writes CARD_DIR/video.mp4.
"""
import argparse, glob, json, os, subprocess, sys
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render  # noqa: E402

XF = 0.25  # seconds of cross-fade between AI clips
SLOW = 1.25  # play AI clips at 80% speed: 8 clips + ending ~ 56s


def run(cmd):
    subprocess.run(cmd, check=True)


def duration(p):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", p],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


BADGE_COL = {"easy": (60, 170, 70), "medium": (230, 160, 30), "hard": (220, 70, 40), "expert": (140, 60, 200)}


def badge(difficulty):
    """Coloured pill: e.g. '★★☆☆ MEDIUM'. Returns BGRA float layer, full video width."""
    from PIL import Image, ImageDraw
    import cards
    lv = cards.LEVELS[difficulty]
    text = f"{lv['stars']}  {lv['label']}"
    f = render.font(["DejaVuSans-Bold.ttf"] + render.F_UI, 46)  # DejaVu has the star glyphs
    tw = f.getlength(text)
    im = Image.new("RGBA", (render.VW, 90), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x0 = (render.VW - tw) / 2 - 28
    d.rounded_rectangle([x0, 8, x0 + tw + 56, 80], radius=36, fill=BADGE_COL[difficulty] + (235,))
    d.text((x0 + 28, 18), text, font=f, fill=(255, 255, 255, 255))
    a = np.array(im).astype(np.float32)
    return np.dstack([a[..., 2], a[..., 1], a[..., 0], a[..., 3] / 255])


def assemble(card_dir, art, name, artist, seed=1, difficulty=None):
    card_dir, art = os.path.abspath(card_dir), os.path.abspath(art)
    clips = sorted(glob.glob(os.path.join(card_dir, "clips", "c*.mp4")))
    if not clips:
        raise SystemExit("no clips found")
    tmp = os.path.join(card_dir, "tmp"); os.makedirs(tmp, exist_ok=True)
    # 1) each clip: motion-interpolate 16 -> 30 fps, upscale and crop to 1080x1920
    up = []
    for c in clips:
        o = os.path.join(tmp, "up_" + os.path.basename(c))
        run(["ffmpeg", "-v", "error", "-y", "-i", c, "-vf",
             f"setpts={SLOW}*PTS,minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:vsbmc=1,"
             "scale=-2:1920:flags=lanczos,crop=1080:1920,unsharp=5:5:0.6,format=yuv420p",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", o])
        up.append(o)
    # 2) chain cross-fades
    durs = [duration(p) for p in up]
    inputs, chain, last, off = [], [], "0:v", 0.0
    for i, p in enumerate(up):
        inputs += ["-i", p]
    for i in range(1, len(up)):
        off += durs[i - 1] - XF
        chain.append(f"[{last}][{i}:v]xfade=transition=fade:duration={XF}:offset={off:.3f}[x{i}]")
        last = f"x{i}"
    ai_dur = sum(durs) - XF * (len(up) - 1)
    # hook text overlay
    hook = render.text_layer(render.VW, 140, [("Guess the card...", render.F_UI, 76, "c", 20, (255, 255, 255), 7)])
    if difficulty:
        hook = np.concatenate([hook, badge(difficulty)], axis=0)
    rgba = np.dstack([hook[..., :3], hook[..., 3:] * 255]).astype(np.uint8)
    hp = os.path.join(tmp, "hook.png"); cv2.imwrite(hp, rgba)
    inputs += ["-i", hp]
    chain.append(f"[{last}][{len(up)}:v]overlay=0:110,format=yuv420p[v]")
    # 3) sand audio for the AI part (pour then brush in each clip, whoosh on the last)
    events, t = [], 0.0
    for i, d in enumerate(durs):
        s = t if i == 0 else t
        if i < len(durs) - 1:
            events += [(s + 0.3, s + d * 0.55, "pour"), (s + d * 0.55, s + d * 0.95, "brush")]
        else:
            events += [(s + 0.4, s + d * 0.9, "whoosh")]
        t += d - XF
    cwd = os.getcwd(); os.chdir(tmp)
    try:
        render.make_audio(events, ai_dur, np.random.default_rng(seed))
        ai = os.path.join(tmp, "ai_part.mp4")
        run(["ffmpeg", "-v", "error", "-y"] + inputs + ["-i", "_audio.wav", "-filter_complex", ";".join(chain),
             "-map", "[v]", "-map", f"{len(up) + 1}:a", "-t", f"{ai_dur:.3f}", "-r", "30",
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-c:a", "aac", "-b:a", "160k", ai])
        # 4) countdown + peel ending from the existing renderer
        end = os.path.join(tmp, "ending.mp4")
        render.render(argparse.Namespace(art=art, name=name, out=end, artist=artist, colours=7,
                                         secs=10, seed=seed, ending_only=True))
    finally:
        os.chdir(cwd)
    # 5) join with a half-second fade
    out = os.path.join(card_dir, "video.mp4")
    d_ai = duration(ai)
    run(["ffmpeg", "-v", "error", "-y", "-i", ai, "-i", end, "-filter_complex",
         f"[0:v]settb=AVTB,fps=30[a];[1:v]settb=AVTB,fps=30[b];[a][b]xfade=transition=fade:duration=0.5:offset={d_ai - 0.5:.3f},format=yuv420p[v];"
         f"[0:a][1:a]acrossfade=d=0.5[au]", "-map", "[v]", "-map", "[au]",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-c:a", "aac", "-b:a", "160k",
         "-movflags", "+faststart", out])
    print(f"wrote {out}: {duration(out):.1f}s")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("card_dir"); ap.add_argument("art"); ap.add_argument("name")
    ap.add_argument("--artist", default="")
    ap.add_argument("--difficulty", default=None, choices=["easy", "medium", "hard", "expert"])
    a = ap.parse_args()
    assemble(a.card_dir, a.art, a.name, a.artist, difficulty=a.difficulty)

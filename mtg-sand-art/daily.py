#!/usr/bin/env python3
"""Pick today's card, fetch it from Scryfall, render the video and write captions.

usage: python3 daily.py                # next card from queue.txt, else a random rare/mythic
       python3 daily.py --card "Sheoldred, the Apocalypse"
Outputs go to out/: video.mp4, captions.json, caption_facebook.txt, caption_instagram.txt,
caption_youtube.txt. history.json records what has been posted.
"""
import argparse, datetime, glob, json, os, re, sys, time
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render  # noqa: E402

API = "https://api.scryfall.com"
HEADERS = {"User-Agent": "mtg-sand-art/1.0", "Accept": "application/json"}
RANDOM_QUERY = "(r:mythic OR r:rare) game:paper -is:digital unique:art -t:basic is:hires"
DISCLAIMER = ("Unofficial Fan Content permitted under the Fan Content Policy. Not approved/endorsed by Wizards. "
              "Portions of the materials used are property of Wizards of the Coast. ©Wizards of the Coast LLC.")

HASHTAGS = {  # kept spoiler-free; Facebook 1-3, Instagram max 5, YouTube 3
    "facebook": ["#MTG", "#MagicTheGathering", "#SandArt"],
    "instagram": ["#MTG", "#MagicTheGathering", "#SandArt", "#MTGArt", "#Satisfying"],
    "youtube": ["#Shorts", "#MTG", "#MagicTheGathering"],
}
HOOKS = [
    "Can you name this card before the sticker peels? 👀",
    "Guess the card from the sand art 👇",
    "Only real Magic players get this one before the reveal 🔥",
    "Name the card before the countdown ends ⏳",
    "How fast can you guess this one?",
]


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def get_json(url, **params):
    for attempt in range(3):
        r = requests.get(url, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(1 + attempt)
    r.raise_for_status()


def load_history():
    p = os.path.join(HERE, "history.json")
    return json.load(open(p)) if os.path.exists(p) else []


def pick_card(name, history):
    done = {h["name"].lower() for h in history}
    if name:
        return get_json(f"{API}/cards/named", exact=name)
    qp = os.path.join(HERE, "queue.txt")
    if os.path.exists(qp):
        for line in open(qp):
            n = line.split("#")[0].strip()
            if n and n.lower() not in done:
                return get_json(f"{API}/cards/named", exact=n)
    for _ in range(10):
        c = get_json(f"{API}/cards/random", q=RANDOM_QUERY)
        if c["name"].lower() not in done:
            return c
        time.sleep(0.2)
    raise SystemExit("could not find an unused card")


def art_for(card, dest_dir=None):
    """Hi-res override in art/<slug>.(jpg|png|webp) wins; otherwise Scryfall's art crop."""
    for p in glob.glob(os.path.join(HERE, "art", slug(card["name"]) + ".*")):
        return p
    face = card["card_faces"][0] if "image_uris" not in card else card
    url = face["image_uris"]["art_crop"]
    dest_dir = dest_dir or os.path.join(HERE, "out")
    os.makedirs(dest_dir, exist_ok=True)
    p = os.path.join(dest_dir, "art.jpg")
    r = requests.get(url, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=60)
    r.raise_for_status()
    open(p, "wb").write(r.content)
    return p


def captions(card, day):
    hook = HOOKS[day.toordinal() % len(HOOKS)]
    artist = card.get("artist", "")
    base = f"{hook}\n\nDrop your guess in the comments — answer is in the video. New card every day."
    credit = f"Art by {artist}." if artist else ""
    out = {}
    for plat, tags in HASHTAGS.items():
        out[plat] = f"{base}\n\n{credit}\n{DISCLAIMER}\n\n{' '.join(tags)}".replace("\n\n\n", "\n\n")
    out["youtube_title"] = f"Guess this Magic card from sand art 🎨 #Shorts"
    out["answer_comment"] = f"Answer: {card['name']} ({card.get('set_name', '')}). Did you get it?"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", default="")
    ap.add_argument("--secs", type=float, default=45)
    a = ap.parse_args()
    day = datetime.date.today()
    history = load_history()
    card = pick_card(a.card.strip(), history)
    print("card:", card["name"], "| artist:", card.get("artist"), "| set:", card.get("set_name"))
    art = art_for(card)
    out = os.path.join(HERE, "out")
    os.makedirs(out, exist_ok=True)
    video = os.path.join(out, "video.mp4")
    args = argparse.Namespace(art=art, name=card["name"], out=video, artist=card.get("artist", ""),
                              colours=7, secs=a.secs, seed=day.toordinal())
    cwd = os.getcwd(); os.chdir(out)
    try:
        dur = render.render(args)
    finally:
        os.chdir(cwd)
    caps = captions(card, day)
    json.dump(dict(card=card["name"], set=card.get("set_name"), artist=card.get("artist"),
                   scryfall=card.get("scryfall_uri"), date=day.isoformat(), seconds=round(dur, 1), **caps),
              open(os.path.join(out, "captions.json"), "w"), indent=2, ensure_ascii=False)
    for plat in ("facebook", "instagram", "youtube"):
        open(os.path.join(out, f"caption_{plat}.txt"), "w").write(caps[plat])
    history.append(dict(date=day.isoformat(), name=card["name"], set=card.get("set_name")))
    json.dump(history, open(os.path.join(HERE, "history.json"), "w"), indent=2)


if __name__ == "__main__":
    main()

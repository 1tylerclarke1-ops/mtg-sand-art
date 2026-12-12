"""Card picking by difficulty. All art comes from Scryfall (any card, any printing / alt art).

Week:  Mon-Tue Easy | Wed-Thu Medium | Fri-Sat Hard | Sun Expert (famous card, alternate art)
Easy/Medium use hand-picked lists first (original printing = the famous art), then EDHREC
popularity from Scryfall. history.json stores the illustration_id so the same art never repeats,
while a different art of the same card can still appear later as an Expert round.
"""
import random, time
import requests

API = "https://api.scryfall.com"
HEADERS = {"User-Agent": "mtg-sand-art/1.0", "Accept": "application/json"}

LEVELS = {
    "easy":   dict(stars="★☆☆☆", label="EASY"),
    "medium": dict(stars="★★☆☆", label="MEDIUM"),
    "hard":   dict(stars="★★★☆", label="HARD"),
    "expert": dict(stars="★★★★", label="EXPERT"),
}
WEEK = ["easy", "easy", "medium", "medium", "hard", "hard", "expert"]  # Monday = 0

EASY = ["Jace, the Mind Sculptor", "Liliana of the Veil", "Chandra, Torch of Defiance", "Nicol Bolas, Dragon-God",
        "Ugin, the Spirit Dragon", "Karn Liberated", "Teferi, Hero of Dominaria", "Gideon, Ally of Zendikar",
        "Elspeth, Sun's Champion", "Garruk Wildspeaker", "Nissa, Who Shakes the World", "Sorin Markov",
        "Ajani Goldmane", "Emrakul, the Aeons Torn", "Griselbrand", "Serra Angel", "Shivan Dragon",
        "Llanowar Elves", "Baneslayer Angel", "Ulamog, the Ceaseless Hunger", "Elesh Norn, Grand Cenobite",
        "Black Lotus"]
MEDIUM = ["Sheoldred, the Apocalypse", "Ragavan, Nimble Pilferer", "Atraxa, Praetors' Voice", "Atraxa, Grand Unifier",
          "Craterhoof Behemoth", "Thalia, Guardian of Thraben", "Tarmogoyf", "Avacyn, Angel of Hope", "The One Ring",
          "Thassa's Oracle", "Snapcaster Mage", "Dark Confidant", "Elesh Norn, Mother of Machines", "Edgar Markov",
          "The Ur-Dragon", "Krenko, Mob Boss", "Omnath, Locus of Creation", "Yuriko, the Tiger's Shadow",
          "Urza, Lord High Artificer", "Gisa and Geralf"]
BASE_Q = "game:paper -is:digital -t:basic -is:token -is:art_series"
POOL_Q = BASE_Q + " (t:creature OR t:planeswalker OR t:legendary)"


def _get(path, **params):
    for attempt in range(4):
        r = requests.get(API + path, params=params, headers=HEADERS, timeout=30)
        if r.status_code == 200:
            time.sleep(0.12)  # Scryfall asks for <10 requests/second
            return r.json()
        if r.status_code == 404:
            return None
        time.sleep(1 + attempt)
    r.raise_for_status()


def difficulty_for(day):
    return WEEK[day.weekday()]


def _art_id(c):
    face = c if "illustration_id" in c else (c.get("card_faces") or [{}])[0]
    return face.get("illustration_id") or c.get("id")


def _has_art(c):
    face = c if "image_uris" in c else (c.get("card_faces") or [{}])[0]
    return bool(face.get("image_uris", {}).get("art_crop"))


def printings(name):
    """Every distinct high-res art of a card, oldest first."""
    r = _get("/cards/search", q=f'!"{name}" {BASE_Q} unique:art is:hires', order="released", dir="asc")
    return [c for c in (r or {}).get("data", []) if _has_art(c)]


def original(name, used):
    for c in printings(name):
        if _art_id(c) not in used:
            return c
    return None


def _edhrec_names(page_from, page_to, rng):
    pages = list(range(page_from, page_to + 1)); rng.shuffle(pages)
    for p in pages:
        r = _get("/cards/search", q=POOL_Q, order="edhrec", page=p)
        names = [c["name"] for c in (r or {}).get("data", [])]
        rng.shuffle(names)
        yield from names


def pick(difficulty, history, rng=None, forced_name=""):
    """Return (card, difficulty). card is a full Scryfall card object for the chosen printing."""
    rng = rng or random.Random()
    used_art = {h.get("art_id") for h in history if h.get("art_id")}
    used_names = {h["name"].lower() for h in history}
    if forced_name:
        c = original(forced_name, used_art) or _get("/cards/named", exact=forced_name)
        return c, difficulty
    if difficulty in ("easy", "medium"):
        for n in (EASY if difficulty == "easy" else MEDIUM):
            if n.lower() not in used_names:
                c = original(n, used_art)
                if c: return c, difficulty
        # hand list used up: most-played cards on EDHREC
        for n in _edhrec_names(1, 3 if difficulty == "easy" else 4, rng):
            if n.lower() not in used_names:
                c = original(n, used_art)
                if c: return c, difficulty
    if difficulty == "hard":
        for n in _edhrec_names(4, 15, rng):
            if n.lower() not in used_names:
                c = original(n, used_art)
                if c: return c, difficulty
    if difficulty == "expert":
        famous = EASY + MEDIUM
        rng.shuffle(famous)
        for n in famous + list(_edhrec_names(1, 2, rng)):
            alts = [c for c in printings(n)[1:] if _art_id(c) not in used_art]  # skip the original art
            if alts:
                return rng.choice(alts), difficulty
    raise SystemExit(f"no unused card found for {difficulty}")


def history_entry(card, day, difficulty):
    return dict(date=day.isoformat(), name=card["name"], set=card.get("set_name"),
                art_id=_art_id(card), artist=card.get("artist"), difficulty=difficulty)

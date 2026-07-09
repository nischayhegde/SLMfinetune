"""Layer 1 — programmatic ACCEPT problem factory.

Every problem is a genuine, self-contained, single-step ratio / unit-rate /
percentage word problem. Labels are guaranteed by construction (no LLM), so
these are the trusted core of the dataset.

Surface diversity without an LLM: each schema composes ``S_VARIANTS`` (scenario
clauses) x ``FRAMES`` (ordering/punctuation) to expose >=30 distinct template
strings, then fills them with randomized entities, currencies, units, names and
numbers. Exactly one ``?`` per problem, by frame construction.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------------------
# Item
# ---------------------------------------------------------------------------
@dataclass
class Item:
    text: str
    label: str
    category: str
    family_id: str
    source: str
    schema: str | None = None
    template_id: str | None = None
    heldout_family: bool = False
    meta: dict = field(default_factory=dict)


SCHEMAS = [
    "unit_rate_total_over_count",
    "unit_rate_rate_times_qty",
    "unit_rate_total_over_rate",
    "proportion",
    "ratio_share",
    "percentage_of",
    "what_percent",
    "find_whole_from_percent",
    "percent_change_final",
]

# ---------------------------------------------------------------------------
# Entity / surface pools
# ---------------------------------------------------------------------------
CURRENCIES = ["$", "€", "£", "¥", "₹"]
NAMES = [
    "Aisha", "Wei", "Diego", "Priya", "Kwame", "Yuki", "Omar", "Sofia", "Liam",
    "Fatima", "Chen", "Ravi", "Nadia", "Mateo", "Ingrid", "Kenji", "Amara",
    "Tomas", "Leila", "Sanjay", "Mei", "Hassan", "Elena", "Kofi", "Anya",
    "Pablo", "Zara", "Noah", "Emeka", "Hana", "Lucas", "Freya", "Arjun",
    "Bianca", "Dmitri", "Grace", "Hiro", "Isabella", "Jamal", "Keiko",
]

COUNTABLES = [
    "pencil", "cookie", "apple", "ticket", "brick", "bottle", "chair", "book",
    "coin", "battery", "marble", "candle", "balloon", "sticker", "button",
    "stamp", "tile", "seed", "cupcake", "token", "medal", "card", "screw",
    "lemon", "peach", "widget", "gadget", "bead", "clip", "magnet",
]
CONTAINERS = ["box", "pack", "bag", "carton", "crate", "case", "bundle", "tin", "tray", "kit"]
MOVERS = ["car", "train", "cyclist", "drone", "runner", "ferry", "truck", "robot", "hiker", "bus"]
RESERVOIRS = ["tank", "pool", "reservoir", "barrel", "cistern", "silo", "vat", "pond", "bucket", "drum"]
INGREDIENTS = ["flour", "sugar", "water", "milk", "oil", "paint", "syrup", "sand", "cocoa", "juice"]
PRODUCTS = ["phone", "laptop", "jacket", "bicycle", "watch", "sofa", "camera", "guitar", "desk", "tent"]
ADJS = ["ripe", "defective", "sold", "available", "damaged", "on sale", "reserved", "expired", "painted", "broken"]

TIME = [("minute", "minutes"), ("hour", "hours"), ("second", "seconds"), ("day", "days"), ("week", "weeks")]
DIST = ["km", "mi", "m", "meters", "miles", "yards", "feet"]
VOL = ["liters", "gallons", "milliliters", "cubic meters", "pints"]

# A broad scenario pool (>=150 unique) for subject variety and the diversity metric.
_DOMAINS = {
    "shopping": ["notebook", "pencil", "backpack", "water bottle", "T-shirt", "charger", "mug", "umbrella", "stapler", "poster", "battery", "keyboard"],
    "cooking": ["cookie", "muffin", "pancake", "loaf", "pizza", "cupcake", "waffle", "bagel", "dumpling", "tortilla", "brownie", "scone"],
    "travel": ["train", "bus", "ferry", "bicycle", "scooter", "airplane", "taxi", "tram", "gondola", "cargo ship", "van", "motorbike"],
    "sports": ["basketball", "tennis ball", "jersey", "medal", "hurdle", "goal", "lap", "racket", "helmet", "cone", "whistle", "trophy"],
    "construction": ["brick", "plank", "tile", "nail", "beam", "pipe", "cable", "panel", "bolt", "cement bag", "window", "door"],
    "biology": ["cell", "bacterium", "seedling", "leaf", "petal", "fish", "beehive", "ant", "coral", "fern", "spore", "tadpole"],
    "finance": ["invoice", "coin", "banknote", "share", "voucher", "chip", "receipt", "bond", "ledger", "deposit", "payment", "transaction"],
    "gaming": ["level", "gem", "potion", "quest", "badge", "avatar", "map tile", "boss", "arrow", "shield", "spell", "portal"],
    "farming": ["apple", "egg", "cow", "chicken", "hay bale", "grain sack", "tomato", "carrot", "sheep", "pumpkin", "sunflower", "beehive"],
    "chemistry": ["beaker", "test tube", "salt crystal", "solution", "droplet", "sample", "reagent", "flask", "pellet", "vial", "gas canister", "electrode"],
    "office": ["report", "folder", "envelope", "printer", "monitor", "binder", "marker", "memo", "stapler", "whiteboard", "cabinet", "lamp"],
    "music": ["song", "album", "ticket", "string", "note", "drumbeat", "concert", "playlist", "chord", "speaker", "microphone", "vinyl record"],
    "school": ["student", "classroom", "exam", "textbook", "ruler", "crayon", "locker", "assignment", "quiz", "chapter", "worksheet", "field trip"],
    "tech": ["server", "request", "packet", "file", "pixel", "download", "upload", "email", "query", "backup", "update", "sensor"],
    "nature": ["tree", "river", "trail", "lake", "rock", "cloud", "raindrop", "snowflake", "pebble", "dune", "waterfall", "canyon"],
}
SCENARIOS = sorted({n for nouns in _DOMAINS.values() for n in nouns})

# ---------------------------------------------------------------------------
# Frames: combine a scenario clause (S/s) with a question clause (Q/q).
# Each frame has exactly one '?'. S_VARIANTS/Q_VARIANTS must contain none.
# ---------------------------------------------------------------------------
FRAMES = [
    "{S}. {Q}?",
    "{S}; {q}?",
    "{S} — {q}?",
    "{S}, and {q}?",
    "Given that {s}, {q}?",
    "{Q} if {s}?",
]


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _build_templates(s_variants: list[str], q_variants: list[str]) -> list[str]:
    out: list[str] = []
    for i, sv in enumerate(s_variants):
        for j, frame in enumerate(FRAMES):
            qv = q_variants[(i + j) % len(q_variants)]
            out.append(frame.format(S=_cap(sv), s=sv, Q=_cap(qv), q=qv))
    return out


def _num(x: float) -> str:
    xi = round(x)
    if abs(x - xi) < 1e-9:
        return str(int(xi))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def _money(x: float) -> str:
    xi = round(x)
    if abs(x - xi) < 1e-9:
        return str(int(xi))
    return f"{x:.2f}"


def _plural(noun: str) -> str:
    return noun + ("es" if noun.endswith(("s", "x", "ch", "sh")) else "s")


# ---------------------------------------------------------------------------
# Per-schema scenario/question clauses + samplers
# ---------------------------------------------------------------------------
# Each sampler returns (fields_dict, meta_dict). meta holds operands for solve().

def _s_total_over_count(rng):
    c = rng.choice(COUNTABLES)
    n = rng.randint(3, 60)
    per = round(rng.uniform(0.2, 9.0), 2)
    total = round(n * per, 2)
    cur = rng.choice(CURRENCIES)
    f = {"container": rng.choice(CONTAINERS), "N": _num(n), "plural": _plural(c),
         "singular": c, "cur": cur, "P": _money(total), "who": rng.choice(NAMES)}
    return f, {"num": total, "den": n}


def _s_rate_times_qty(rng):
    mover = rng.choice(MOVERS)
    r = rng.randint(4, 90)
    q = rng.randint(2, 12)
    unit = rng.choice(DIST)
    tu_s, tu_p = rng.choice(TIME[:3])  # minute/hour/second
    f = {"mover": mover, "r": _num(r), "unit": unit, "tu": tu_s, "tu_plural": tu_p,
         "q": _num(q), "who": rng.choice(NAMES)}
    return f, {"a": r, "b": q}


def _s_total_over_rate(rng):
    res = rng.choice(RESERVOIRS)
    r = rng.randint(2, 40)
    steps = rng.randint(3, 30)
    total = r * steps
    unit = rng.choice(VOL)
    tu_s, tu_p = rng.choice(TIME[:3])
    f = {"reservoir": res, "T": _num(total), "unit": unit, "r": _num(r),
         "tu": tu_s, "tu_plural": tu_p}
    return f, {"num": total, "den": r}


def _s_proportion(rng):
    ing = rng.choice(INGREDIENTS)
    thing = rng.choice(COUNTABLES)
    b = rng.randint(2, 12)
    a = rng.randint(2, 40)
    c = rng.randint(2, 30)
    unit = rng.choice(["cups", "grams", "liters", "spoons", "ml"])
    f = {"ingredient": ing, "a": _num(a), "unit": unit, "thing_plural": _plural(thing),
         "b": _num(b), "c": _num(c)}
    return f, {"a": a, "b": b, "c": c}


def _s_ratio_share(rng):
    m = rng.randint(2, 7)
    n = rng.randint(2, 7)
    part = rng.randint(4, 40)
    total = (m + n) * part
    unit = rng.choice(["liters", "kg", "coins", "hectares", "tokens", "points"])
    resource = rng.choice(["prize money", "paint", "harvest", "budget", "land", "sand", "reward"])
    f = {"total": _num(total), "unit": unit, "m": _num(m), "n": _num(n),
         "resource": resource, "first": rng.choice(["first", "larger", "second"])}
    # answer = share for group m
    return f, {"total": total, "m": m, "n": n}


def _s_percentage_of(rng):
    subject = rng.choice(SCENARIOS)
    unit = rng.choice(["items", "units", "kg", "liters", "boxes", "pieces"])
    w = rng.randint(20, 800)
    p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 60, 75])
    adj = rng.choice(ADJS)
    f = {"subject": subject, "unit": unit, "W": _num(w), "P": _num(p), "adj": adj}
    return f, {"p": p, "w": w}


def _s_what_percent(rng):
    subject = rng.choice(SCENARIOS)
    whole = rng.randint(20, 400)
    part = rng.randint(1, whole)
    adj = rng.choice(ADJS)
    f = {"subject": _plural(subject), "whole": _num(whole), "part": _num(part), "adj": adj}
    return f, {"part": part, "whole": whole}


def _s_find_whole(rng):
    thing = rng.choice(PRODUCTS)
    p = rng.choice([10, 12, 15, 20, 25, 30, 40, 50, 60, 75])
    whole = rng.randint(40, 900)
    part = round(whole * p / 100, 2)
    cur = rng.choice(CURRENCIES)
    f = {"whole_thing": thing, "P": _num(p), "part": _money(part), "cur": cur}
    return f, {"part": part, "p": p}


def _s_percent_change(rng):
    item = rng.choice(PRODUCTS + COUNTABLES)
    base = rng.randint(20, 500)
    p = rng.choice([5, 10, 12, 15, 20, 25, 30, 40])
    up = rng.random() < 0.5
    word = rng.choice(["marked up", "increased"]) if up else rng.choice(["discounted", "reduced"])
    cur = rng.choice(CURRENCIES)
    f = {"item": item, "cur": cur, "base": _num(base), "P": _num(p), "direction": word}
    return f, {"base": base, "p": p, "up": up}


# scenario / question clause banks (no '?' inside)
_CLAUSES: dict[str, dict] = {
    "unit_rate_total_over_count": {
        "s": [
            "a {container} of {N} {plural} costs {cur}{P}",
            "{who} paid {cur}{P} for a {container} of {N} {plural}",
            "a shop sells a {container} holding {N} {plural} for {cur}{P}",
            "a {container} with {N} {plural} is priced at {cur}{P}",
            "{N} {plural} are packed in a {container} costing {cur}{P}",
        ],
        "q": ["what is the price per {singular}", "how much does one {singular} cost",
               "what is the cost of a single {singular}"],
        "sample": _s_total_over_count,
    },
    "unit_rate_rate_times_qty": {
        "s": [
            "a {mover} travels {r} {unit} every {tu}",
            "{who}'s {mover} moves at {r} {unit} per {tu}",
            "a {mover} covers {r} {unit} each {tu}",
            "a {mover} keeps a steady {r} {unit} per {tu}",
            "a {mover} goes {r} {unit} in one {tu}",
        ],
        "q": ["how far does it travel in {q} {tu_plural}", "what distance does it cover in {q} {tu_plural}",
               "how far will it go in {q} {tu_plural}"],
        "sample": _s_rate_times_qty,
    },
    "unit_rate_total_over_rate": {
        "s": [
            "a {reservoir} holds {T} {unit} and drains at {r} {unit} per {tu}",
            "a {reservoir} contains {T} {unit} and empties {r} {unit} each {tu}",
            "a full {reservoir} of {T} {unit} loses {r} {unit} per {tu}",
            "a {reservoir} with {T} {unit} is pumped out at {r} {unit} a {tu}",
            "a {reservoir} storing {T} {unit} releases {r} {unit} every {tu}",
        ],
        "q": ["how many {tu_plural} does it take to empty", "how long in {tu_plural} until it is empty",
               "how many {tu_plural} are needed to drain it"],
        "sample": _s_total_over_rate,
    },
    "proportion": {
        "s": [
            "a recipe uses {a} {unit} of {ingredient} for {b} {thing_plural}",
            "{a} {unit} of {ingredient} are needed to make {b} {thing_plural}",
            "a formula calls for {a} {unit} of {ingredient} per {b} {thing_plural}",
            "making {b} {thing_plural} takes {a} {unit} of {ingredient}",
            "a batch of {b} {thing_plural} requires {a} {unit} of {ingredient}",
        ],
        "q": ["how many {unit} are needed for {c} {thing_plural}",
               "how many {unit} of {ingredient} make {c} {thing_plural}",
               "how much {ingredient} in {unit} is needed for {c} {thing_plural}"],
        "sample": _s_proportion,
    },
    "ratio_share": {
        "s": [
            "a total of {total} {unit} of {resource} is split in the ratio {m} to {n}",
            "{total} {unit} of {resource} are divided between two groups in the ratio {m}:{n}",
            "{resource} of {total} {unit} is shared in the ratio {m} to {n}",
            "two teams split {total} {unit} of {resource} in the ratio {m}:{n}",
            "a pile of {total} {unit} of {resource} is apportioned {m} to {n}",
        ],
        "q": ["how much does the {first} group get in {unit}",
               "how many {unit} does the {first} share receive",
               "what is the {first} share in {unit}"],
        "sample": _s_ratio_share,
    },
    "percentage_of": {
        "s": [
            "a batch of {W} {unit} of {subject} has {P}% {adj}",
            "out of {W} {unit} of {subject}, {P}% are {adj}",
            "a warehouse stores {W} {unit} of {subject} and {P}% are {adj}",
            "{P}% of the {W} {unit} of {subject} turned out {adj}",
            "a shipment of {W} {unit} of {subject} is {P}% {adj}",
        ],
        "q": ["how many {unit} are {adj}", "how many {unit} does that represent",
               "what is that in {unit}"],
        "sample": _s_percentage_of,
    },
    "what_percent": {
        "s": [
            "out of {whole} {subject}, {part} are {adj}",
            "a group of {whole} {subject} includes {part} that are {adj}",
            "{part} of the {whole} {subject} are {adj}",
            "a survey of {whole} {subject} found {part} {adj}",
            "among {whole} {subject}, {part} came out {adj}",
        ],
        "q": ["what percentage are {adj}", "what percent of them are {adj}",
               "what percentage of the {subject} are {adj}"],
        "sample": _s_what_percent,
    },
    "find_whole_from_percent": {
        "s": [
            "a deposit of {cur}{part} is {P}% of a {whole_thing}'s price",
            "{cur}{part} represents {P}% of the cost of a {whole_thing}",
            "paying {cur}{part} covers {P}% of a {whole_thing}",
            "a {P}% down payment on a {whole_thing} comes to {cur}{part}",
            "{cur}{part} is {P}% of what a {whole_thing} costs",
        ],
        "q": ["what is the full price of the {whole_thing}", "what does the {whole_thing} cost in full",
               "what is the {whole_thing}'s total price"],
        "sample": _s_find_whole,
    },
    "percent_change_final": {
        "s": [
            "a {cur}{base} {item} is {direction} by {P}%",
            "the price of a {cur}{base} {item} is {direction} by {P}%",
            "a {item} costing {cur}{base} is {direction} by {P}%",
            "a store {direction} a {cur}{base} {item} by {P}%",
            "a {cur}{base} {item} has its price {direction} by {P}%",
        ],
        "q": ["what is its final price", "what is the new price", "what does it cost now"],
        "sample": _s_percent_change,
    },
}

TEMPLATES: dict[str, list[str]] = {
    s: _build_templates(_CLAUSES[s]["s"], _CLAUSES[s]["q"]) for s in SCHEMAS
}


def _family_id(schema: str, rng: random.Random) -> str:
    return f"{schema}-{rng.getrandbits(48):012x}"


def make_accept(schema: str, rng: random.Random) -> Item:
    if schema not in SCHEMAS:
        raise ValueError(f"unknown schema {schema!r}")
    cfg = _CLAUSES[schema]
    f, meta = cfg["sample"](rng)
    si = rng.randrange(len(cfg["s"]))
    qi = rng.randrange(len(cfg["q"]))
    fi = rng.randrange(len(FRAMES))
    s_filled = cfg["s"][si].format(**f)
    q_filled = cfg["q"][qi].format(**f)
    text = FRAMES[fi].format(S=_cap(s_filled), s=s_filled, Q=_cap(q_filled), q=q_filled)
    meta = dict(meta)
    meta["_schema"] = schema
    # Filled clauses + fields let the mutation engine build true minimal pairs.
    meta["_s"] = s_filled
    meta["_q"] = q_filled
    meta["_f"] = f
    return Item(
        text=text,
        label="ACCEPT",
        category=f"ACCEPT::{schema}",
        family_id=_family_id(schema, rng),
        source="factory",
        schema=schema,
        template_id=f"{schema}#s{si}q{qi}f{fi}",
        meta=meta,
    )


def generate_accepts(n_per_schema: int, seed: int) -> list[Item]:
    rng = random.Random(seed)
    items: list[Item] = []
    for schema in SCHEMAS:
        for _ in range(n_per_schema):
            items.append(make_accept(schema, rng))
    return items


def solve(item: Item) -> float | None:
    """Return the single-step answer implied by the item's operands (>0)."""
    m = item.meta
    s = m.get("_schema", item.schema)
    if s in ("unit_rate_total_over_count", "unit_rate_total_over_rate"):
        return m["num"] / m["den"]
    if s == "unit_rate_rate_times_qty":
        return m["a"] * m["b"]
    if s == "proportion":
        return m["a"] / m["b"] * m["c"]
    if s == "ratio_share":
        return m["total"] * m["m"] / (m["m"] + m["n"])
    if s == "percentage_of":
        return m["p"] / 100 * m["w"]
    if s == "what_percent":
        return m["part"] / m["whole"] * 100
    if s == "find_whole_from_percent":
        return m["part"] / (m["p"] / 100)
    if s == "percent_change_final":
        return m["base"] * (1 + m["p"] / 100) if m["up"] else m["base"] * (1 - m["p"] / 100)
    return None

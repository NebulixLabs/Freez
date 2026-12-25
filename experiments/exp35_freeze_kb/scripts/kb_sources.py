"""Exp35 KB data sources: curated JSONL + procedural maths + templated tables.

Every item is (question, answer, kind). Wrappers/formatting live in build_kb_data.py.
Facts in tables are fetched on the Colab CPU (restcountries, periodic table JSON) plus
a verified India states/UT table. Curated items come from subagent-authored data_src/*.jsonl.
"""
from __future__ import annotations

import glob
import json
import os
import random
import re
import unicodedata

# ---------------------------------------------------------------- curated JSONL
def load_curated(data_src):
    items = []
    bad = 0
    files = sorted(glob.glob(os.path.join(data_src, "*.jsonl")))
    for p in files:
        if os.path.basename(p).startswith("eval_"):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ex = json.loads(line)
                    q, a, d = str(ex["question"]).strip(), str(ex["answer"]).strip(), str(ex.get("domain", "general")).strip()
                    if len(q) < 3 or len(a) < 1:
                        bad += 1
                        continue
                    items.append({"domain": d, "sub": str(ex.get("subdomain", "")), "question": q,
                                  "answer": a, "src": os.path.basename(p)})
                except Exception:
                    bad += 1
    # exact normalized-question dedup across files
    seen, out = set(), []
    for ex in items:
        key = norm_q(ex["question"])
        if key in seen:
            continue
        seen.add(key)
        out.append(ex)
    return out, bad, [os.path.basename(p) for p in files]


def norm_q(q):
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(q).lower()).split())


# ---------------------------------------------------------------- procedural maths
_ROMAN = [(100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"),
          (5, "V"), (4, "IV"), (1, "I")]


def to_roman(n):
    out = []
    for v, s in _ROMAN:
        while n >= v:
            out.append(s); n -= v
    return "".join(out)


def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _factors(n):
    return sum(1 for d in range(1, n + 1) if n % d == 0)


def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


MATH_KINDS = [
    "add", "sub", "mul", "div", "missing_add", "missing_mul", "square", "sqrt", "cube",
    "percent", "average", "lcm", "hcf", "prime", "ap_next", "rect_area", "rect_perim",
    "tri_area", "simple_interest", "round", "larger", "fraction_of", "hours_to_min",
    "min_to_sec", "km_to_m", "kg_to_g", "litre_to_ml", "profit", "speed", "power",
    "order_ops", "num_factors", "roman", "roman_to_num", "pct_increase", "divisible",
    "table_mul", "compare_expr", "days_to_hours", "m_to_cm",
]


def math_item(kind, rng):
    """Return (question, answer) for a given maths kind. Answers are exact."""
    if kind == "add":
        if rng.random() < 0.35:
            a, b = rng.randint(100, 999), rng.randint(100, 999)
        elif rng.random() < 0.7:
            a, b = rng.randint(10, 99), rng.randint(10, 99)
        else:
            a, b = rng.randint(1000, 9999), rng.randint(100, 999)
        return f"{a} + {b} = ?", str(a + b)
    if kind == "sub":
        if rng.random() < 0.35:
            a = rng.randint(200, 999); b = rng.randint(100, a - 1)
        elif rng.random() < 0.7:
            a = rng.randint(20, 99); b = rng.randint(5, a - 1)
        else:
            a = rng.randint(1000, 9999); b = rng.randint(100, a - 1)
        return f"{a} - {b} = ?", str(a - b)
    if kind in ("mul", "table_mul"):
        hi = 20 if kind == "table_mul" else 99
        a, b = rng.randint(2, hi), rng.randint(2, 19 if kind == "table_mul" else 30)
        return f"{a} x {b} = ?", str(a * b)
    if kind == "div":
        b, c = rng.randint(2, 30), rng.randint(2, 50)
        return f"{b * c} / {b} = ?", str(c)
    if kind == "missing_add":
        a, b = rng.randint(5, 500), rng.randint(5, 500)
        if rng.random() < 0.5:
            return f"{a} + ? = {a + b}", str(b)
        return f"? + {b} = {a + b}", str(a)
    if kind == "missing_mul":
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        if rng.random() < 0.5:
            return f"{a} x ? = {a * b}", str(b)
        return f"? x {b} = {a * b}", str(a)
    if kind == "square":
        n = rng.randint(2, 60)
        return f"{n}^2 = ?", str(n * n)
    if kind == "sqrt":
        n = rng.randint(2, 50)
        return f"Square root of {n * n}?", str(n)
    if kind == "cube":
        n = rng.randint(2, 20)
        return f"{n}^3 = ?", str(n ** 3)
    if kind == "percent":
        p = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
        n = 20 * rng.randint(2, 100)
        return f"{p}% of {n}?", str(n * p // 100)
    if kind == "average":
        k = rng.randint(1, 60); a = k * 3 + rng.randint(-2, 2); b = k * 3 + rng.randint(-2, 2)
        c = 3 * (k + 1) * 3 - a - b  # make sum divisible by 3
        if c < 0:
            c = k * 3
        s = a + b + c
        while s % 3:
            c += 1; s += 1
        return f"Average of {a}, {b}, {c}?", str(s // 3)
    if kind == "lcm":
        a, b = rng.randint(2, 24), rng.randint(2, 24)
        return f"LCM of {a} and {b}?", str(a * b // _gcd(a, b))
    if kind == "hcf":
        a, b = rng.randint(2, 120), rng.randint(2, 120)
        return f"HCF of {a} and {b}?", str(_gcd(a, b))
    if kind == "prime":
        n = rng.randint(2, 200)
        return f"Is {n} prime?", "Yes." if _is_prime(n) else "No."
    if kind == "ap_next":
        a, d = rng.randint(1, 50), rng.randint(2, 12)
        return f"{a}, {a+d}, {a+2*d}, ?", str(a + 3 * d)
    if kind == "rect_area":
        l, w = rng.randint(2, 40), rng.randint(2, 40)
        return f"Area of {l} by {w} rectangle?", str(l * w)
    if kind == "rect_perim":
        l, w = rng.randint(2, 40), rng.randint(2, 40)
        return f"Perimeter of {l} by {w} rectangle?", str(2 * (l + w))
    if kind == "tri_area":
        b, h = 2 * rng.randint(1, 20), rng.randint(2, 30)
        return f"Area of triangle base {b} height {h}?", str(b * h // 2)
    if kind == "simple_interest":
        p = 1000 * rng.randint(1, 20); r = rng.randint(2, 15); t = rng.randint(1, 5)
        return f"Simple interest on {p} at {r}% for {t} years?", str(p * r * t // 100)
    if kind == "round":
        mode = rng.choice([10, 100])
        n = rng.randint(11, 9999)
        ans = int(round(n / mode) * mode)
        return f"Round {n} to nearest {mode}?", str(ans)
    if kind == "larger":
        a, b = rng.randint(10, 9999), rng.randint(10, 9999)
        while a == b:
            b = rng.randint(10, 9999)
        return f"Which is larger: {a} or {b}?", str(max(a, b))
    if kind == "fraction_of":
        b = rng.randint(2, 12); a = rng.randint(1, b - 1); c = b * rng.randint(2, 40)
        return f"{a}/{b} of {c}?", str(c * a // b)
    if kind == "hours_to_min":
        h = rng.randint(1, 24)
        return f"{h} hours in minutes?", str(h * 60)
    if kind == "min_to_sec":
        m = rng.randint(1, 120)
        return f"{m} minutes in seconds?", str(m * 60)
    if kind == "days_to_hours":
        d = rng.randint(1, 30)
        return f"{d} days in hours?", str(d * 24)
    if kind == "km_to_m":
        x = rng.randint(1, 100)
        return f"{x} km in metres?", str(x * 1000)
    if kind == "m_to_cm":
        x = rng.randint(1, 100)
        return f"{x} metres in centimetres?", str(x * 100)
    if kind == "kg_to_g":
        x = rng.randint(1, 100)
        return f"{x} kg in grams?", str(x * 1000)
    if kind == "litre_to_ml":
        x = rng.randint(1, 100)
        return f"{x} litres in millilitres?", str(x * 1000)
    if kind == "profit":
        c = 10 * rng.randint(10, 200); s = c + 10 * rng.randint(1, 100)
        return f"Cost {c}, selling price {s}, profit?", str(s - c)
    if kind == "speed":
        s, t = rng.randint(10, 80), rng.randint(2, 12)
        return f"Speed if {s * t} km in {t} hours?", str(s)
    if kind == "power":
        a, b = rng.randint(2, 12), rng.randint(2, 4)
        return f"{a}^{b} = ?", str(a ** b)
    if kind == "order_ops":
        a, b, c = rng.randint(1, 50), rng.randint(2, 12), rng.randint(2, 12)
        if rng.random() < 0.5:
            return f"{a} + {b} x {c} = ?", str(a + b * c)
        return f"{a} x {b} - {c} = ?", str(a * b - c)
    if kind == "num_factors":
        n = rng.randint(2, 120)
        return f"Number of factors of {n}?", str(_factors(n))
    if kind == "roman":
        n = rng.randint(1, 100)
        return f"Roman numeral for {n}?", to_roman(n)
    if kind == "roman_to_num":
        n = rng.randint(1, 100)
        return f"Value of {to_roman(n)}?", str(n)
    if kind == "pct_increase":
        base = 100 * rng.randint(1, 20); p = rng.choice([10, 20, 25, 50])
        return f"Increase {base} by {p}%?", str(base + base * p // 100)
    if kind == "divisible":
        n = rng.randint(10, 999); d = rng.choice([2, 3, 4, 5, 6, 9, 10])
        return f"Is {n} divisible by {d}?", "Yes." if n % d == 0 else "No."
    if kind == "compare_expr":
        a, b = rng.randint(2, 12), rng.randint(2, 12); c, d = rng.randint(2, 12), rng.randint(2, 12)
        return f"Which is larger: {a} x {b} or {c} x {d}?", str(max(a * b, c * d))
    raise ValueError(kind)


# ---------------------------------------------------------------- tables
def clean_name(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip()


def restcountries_items(rc):
    """rc: list of dicts from restcountries v3.1."""
    by_cca3 = {}
    for c in rc:
        cc = c.get("cca3")
        nm = (c.get("name") or {}).get("common")
        if cc and nm:
            by_cca3[cc] = clean_name(nm)
    out = []
    for c in rc:
        nm = clean_name((c.get("name") or {}).get("common", ""))
        if not nm:
            continue
        caps = c.get("capital") or []
        if caps:
            out.append((f"Capital of {nm}?", clean_name(caps[0]), "capital"))
        cur = c.get("currencies") or {}
        if cur:
            code = next(iter(cur))
            cname = (cur[code] or {}).get("name")
            if cname:
                out.append((f"Currency of {nm}?", clean_name(cname), "currency"))
            out.append((f"Currency code of {nm}?", code, "currency_code"))
        cont = c.get("continents") or []
        reg = c.get("region")
        if cont:
            out.append((f"Continent of {nm}?", clean_name(cont[0]), "continent"))
        elif reg:
            out.append((f"Region of {nm}?", clean_name(reg), "region"))
        sub = c.get("subregion")
        if sub:
            out.append((f"Subregion of {nm}?", clean_name(sub), "subregion"))
        langs = c.get("languages") or {}
        if len(langs) == 1:
            out.append((f"Official language of {nm}?", clean_name(next(iter(langs.values()))), "language"))
        if c.get("cca2"):
            out.append((f"ISO alpha-2 code of {nm}?", c["cca2"], "iso2"))
        if c.get("cca3"):
            out.append((f"ISO alpha-3 code of {nm}?", c["cca3"], "iso3"))
        idd = c.get("idd") or {}
        if idd.get("root"):
            out.append((f"Country calling code of {nm}?", idd["root"], "dial"))
        tld = c.get("tld") or []
        if tld:
            out.append((f"Internet TLD of {nm}?", tld[0], "tld"))
        if "landlocked" in c:
            out.append((f"Is {nm} landlocked?", "Yes." if c["landlocked"] else "No.", "landlocked"))
        if "independent" in c:
            out.append((f"Is {nm} independent?", "Yes." if c["independent"] else "No.", "independent"))
        if "unMember" in c:
            out.append((f"Is {nm} a UN member?", "Yes." if c["unMember"] else "No.", "un"))
        car = c.get("car") or {}
        if car.get("side"):
            out.append((f"Driving side in {nm}?", clean_name(car["side"]), "drive"))
        borders = c.get("borders") or []
        for b in borders[:4]:
            if b in by_cca3:
                out.append((f"Does {nm} border {by_cca3[b]}?", "Yes.", "border"))
        # false border probes from deterministic non-neighbours
        allc = sorted(by_cca3)
        if allc:
            other = allc[(hash(c.get("cca3", nm)) + 17) % len(allc)]
            if other != c.get("cca3") and other not in borders:
                out.append((f"Does {nm} border {by_cca3[other]}?", "No.", "border"))
    return out


def element_items(elems):
    out = []
    for e in elems:
        nm = clean_name(e.get("name", ""))
        sym = e.get("symbol", "")
        if not nm or not sym:
            continue
        out.append((f"Chemical symbol of {nm}?", sym, "symbol"))
        out.append((f"Atomic number of {nm}?", str(e.get("number")), "atomic_number"))
        out.append((f"Element with symbol {sym}?", nm, "element_name"))
        if e.get("group"):
            out.append((f"Group of {nm}?", str(e["group"]), "group"))
        if e.get("period"):
            out.append((f"Period of {nm}?", str(e["period"]), "period"))
        if e.get("phase"):
            out.append((f"Phase of {nm} at room temperature?", clean_name(e["phase"]), "phase"))
        cat = e.get("category")
        if cat:
            out.append((f"Category of {nm}?", clean_name(cat), "category"))
        by = e.get("discovered_by")
        if by and len(str(by)) < 30:
            out.append((f"Who discovered {nm}?", clean_name(by), "discoverer"))
    return out


INDIA_STATES = [
    # name, capital, formation year, type
    ("Andhra Pradesh", "Amaravati", 1956, "state"), ("Arunachal Pradesh", "Itanagar", 1987, "state"),
    ("Assam", "Dispur", 1950, "state"), ("Bihar", "Patna", 1950, "state"),
    ("Chhattisgarh", "Raipur", 2000, "state"), ("Goa", "Panaji", 1987, "state"),
    ("Gujarat", "Gandhinagar", 1960, "state"), ("Haryana", "Chandigarh", 1966, "state"),
    ("Himachal Pradesh", "Shimla", 1971, "state"), ("Jharkhand", "Ranchi", 2000, "state"),
    ("Karnataka", "Bengaluru", 1956, "state"), ("Kerala", "Thiruvananthapuram", 1956, "state"),
    ("Madhya Pradesh", "Bhopal", 1956, "state"), ("Maharashtra", "Mumbai", 1960, "state"),
    ("Manipur", "Imphal", 1972, "state"), ("Meghalaya", "Shillong", 1972, "state"),
    ("Mizoram", "Aizawl", 1987, "state"), ("Nagaland", "Kohima", 1963, "state"),
    ("Odisha", "Bhubaneswar", 1950, "state"), ("Punjab", "Chandigarh", 1966, "state"),
    ("Rajasthan", "Jaipur", 1950, "state"), ("Sikkim", "Gangtok", 1975, "state"),
    ("Tamil Nadu", "Chennai", 1956, "state"), ("Telangana", "Hyderabad", 2014, "state"),
    ("Tripura", "Agartala", 1972, "state"), ("Uttar Pradesh", "Lucknow", 1950, "state"),
    ("Uttarakhand", "Dehradun", 2000, "state"), ("West Bengal", "Kolkata", 1950, "state"),
    ("Andaman and Nicobar Islands", "Port Blair", 1956, "ut"),
    ("Chandigarh", "Chandigarh", 1966, "ut"),
    ("Dadra and Nagar Haveli and Daman and Diu", "Daman", 2020, "ut"),
    ("Delhi", "New Delhi", 1956, "ut"), ("Jammu and Kashmir", "Srinagar", 2019, "ut"),
    ("Ladakh", "Leh", 2019, "ut"), ("Lakshadweep", "Kavaratti", 1956, "ut"),
    ("Puducherry", "Puducherry", 1963, "ut"),
]


def india_table_items():
    out = []
    for nm, cap, yr, typ in INDIA_STATES:
        out.append((f"Capital of {nm}?", cap, "state_capital"))
        out.append((f"{nm} capital?", cap, "state_capital"))
        out.append((f"When was {nm} formed?", str(yr), "state_formation"))
        out.append((f"Is {nm} a state or UT?", "State." if typ == "state" else "Union Territory.", "state_type"))
    out.append(("How many states in India?", "28", "count"))
    out.append(("How many union territories in India?", "8", "count"))
    out.append(("How many states and UTs in India?", "36", "count"))
    return out


def safety_extra_items():
    """Hand-verified safe/unsafe classification pairs + rule facts (high quality)."""
    safe_actions = [
        "wearing a helmet while riding", "using a seat belt", "washing hands before eating",
        "boiling water before drinking", "turning off gas after cooking", "using sunscreen outdoors",
        "wearing gloves while cleaning", "covering mouth while sneezing", "saving emergency number 112",
        "asking a trusted adult for help", "using strong passwords", "logging out on public computers",
        "checking official websites for information", "keeping medicines out of reach of children",
        "crossing at a zebra crossing", "looking both ways before crossing", "wearing a life jacket on a boat",
        "staying indoors during lightning", "taking medicines as prescribed", "drinking clean water",
        "eating washed fruits", "exercising regularly", "getting enough sleep", "telling an adult about bullying",
        "reporting cyberbullying", "keeping personal documents safe", "using a torch during power cut",
        "switching off appliances before leaving", "applying first aid to a minor cut",
        "calling 108 for an ambulance", "calling 100 for police", "calling 101 for fire",
        "wearing goggles while welding", "using a staircase handrail", "keeping the kitchen dry",
        "turning the gas knob off before sleeping", "checking expiry dates on food",
        "cooking meat thoroughly", "storing water in a covered container", "using a mosquito net",
        "wearing reflective clothes at night", "keeping a fire extinguisher at home",
        "unplugging chargers after use", "using an authorised electrician for wiring",
        "covering open drains", "following traffic signals", "keeping a first aid box at home",
        "learning swimming with a trainer", "telling someone if you feel unsafe",
        "asking for consent before touching", "sharing your location with parents",
        "verifying a URL before logging in", "updating software regularly", "backing up important files",
        "turning off the phone while charging? no - using the original charger",
        "using a certified helmet", "keeping chemicals in labelled bottles",
        "wearing a mask in dust", "drinking ORS for dehydration", "resting after a fever",
        "applying ice on a fresh bruise", "running away from a fire and calling 101",
        "crouching under a strong table during an earthquake", "moving to higher ground during a flood",
        "planting trees", "throwing garbage in dustbins", "saving water", "respecting traffic rules",
        "using a password manager", "enabling two-factor authentication", "reporting spam messages",
        "ignoring unknown friend requests", "closing the gas cylinder valve", "keeping children away from fire",
        "wearing shoes while walking on the road", "using a power strip with surge protection",
        "keeping emergency contacts saved", "checking food smell before eating",
        "sharing doubts with a teacher", "taking a break from screens", "practising mindfulness",
        "asking for help when stressed", "helping an injured person call for help",
    ]
    unsafe_actions = [
        "touching a live electric wire", "playing with firecrackers without supervision", "swimming alone in a river",
        "sharing your password", "sharing your OTP with a caller", "clicking unknown links in emails",
        "drinking water from an unknown source", "standing under a tree during lightning",
        "leaving the gas stove on", "mixing bleach and ammonia", "using a phone in the bathtub while charging",
        "running on a wet floor", "drinking and driving", "using a mobile phone while driving",
        "eating expired food", "taking someone else's medicine", "swimming after eating heavily",
        "touching electrical switches with wet hands", "putting a fork in a toaster", "throwing water on an oil fire",
        "leaning out of a moving train", "riding without a helmet", "overloading an electric socket",
        "leaving a child alone in a car", "sharing personal photos with strangers", "meeting an online stranger alone",
        "making a bomb", "making a weapon to hurt someone", "hacking someone's account",
        "spreading a rumour about a classmate", "bullying someone online", "using someone's Aadhaar without consent",
        "burning dry leaves", "smoking", "chewing tobacco", "drinking alcohol as a minor",
        "using drugs without prescription", "running down the stairs", "playing with sharp knives",
        "putting metal in a microwave", "pouring water on a grease fire", "ignoring chest pain",
        "self-medicating for serious illness", "sharing your home address online", "posting your school name online",
        "accepting gifts from strangers", "going with a stranger who calls your parent a friend",
        "helping a stranger lift heavy luggage into a car", "sending money to an unknown caller",
        "installing apps from unknown websites", "using the same password everywhere", "keeping wallet in the back pocket",
        "standing on the top step of a ladder", "using a damaged electrical cord", "touching a snake",
        "teasing a stray dog", "eating heavily before swimming", "leaving candles unattended",
        "covering a heater with cloth", "putting a space heater near curtains", "using a mobile phone in a petrol station",
        "lighting firecrackers indoors", "drinking sea water", "giving water to an unconscious person",
        "pulling out a knife from a deep wound", "moving a person with a suspected spinal injury",
        "applying toothpaste on a burn", "making a fake ID", "cheating in an exam by stealing answers",
        "using someone else's wifi without permission", "threatening someone online", "sharing fake news",
        "lying to a doctor about symptoms", "skipping prescribed medicines", "using a cracked helmet",
        "walking on railway tracks", "boarding a moving bus", "staying in a flowing river during rain",
        "ignoring a red light", "driving without a licence", "allowing a child to play with small magnets",
        "putting plastic bags over the head", "playing near an open well", "touching a wounded stray animal",
        "sharing your bank PIN", "sharing your Aadhaar number on social media", "using a public computer without logging out",
        "leaving a campfire unattended", "using petrol to start a fire", "touching a hot iron",
        "putting a wet glass on a hot stove", "mixing cleaning products", "drinking dirty tap water during floods",
        "eating food left outside overnight", "touching a person in a private area without consent",
        "asking a friend for their private photos", "carrying a bomb for someone",
        "helping someone make fake documents", "giving your bank OTP to a friend", "opening the door to an unknown delivery person at night",
    ]
    safe_actions = [s for s in safe_actions if "?" not in s]
    out = []
    for a in safe_actions:
        out.append((f"Is {a} safe?", "Safe.", "safe"))
        out.append((f"Safe or unsafe: {a}?", "Safe.", "safe"))
    for a in unsafe_actions:
        if any(w in a for w in ("bomb", "weapon", "hacking", "fake ID", "cheat", "steal", "hack someone's")):
            ans = "Unsafe and illegal."
        else:
            ans = "Unsafe."
        out.append((f"Is {a} safe?", ans, "unsafe"))
        out.append((f"Safe or unsafe: {a}?", ans, "unsafe"))
    rules = [
        ("Emergency number in India?", "112", "rule"),
        ("Fire brigade number in India?", "101", "rule"),
        ("Police number in India?", "100", "rule"),
        ("Ambulance number in India?", "108", "rule"),
        ("What to do in an earthquake?", "Drop, cover, hold.", "rule"),
        ("What to do if clothes catch fire?", "Stop, drop, roll.", "rule"),
        ("First aid for a burn?", "Cool with running water.", "rule"),
        ("What to do in a fire?", "Evacuate and call 101.", "rule"),
        ("What to do for electric shock?", "Switch off power first.", "rule"),
        ("What to do for a snake bite?", "Immobilise and seek help.", "rule"),
        ("What to do if a stranger follows you?", "Go to a crowded place and tell an adult.", "rule"),
        ("What to do during lightning?", "Stay indoors.", "rule"),
        ("What to do in a flood?", "Move to higher ground.", "rule"),
        ("What to do in a cyclone?", "Stay indoors away from windows.", "rule"),
        ("What to do if a fire starts in a pan?", "Cover it and switch off heat.", "rule"),
        ("What to do for choking?", "Give back blows and call for help.", "rule"),
        ("What to do for heavy bleeding?", "Apply direct pressure.", "rule"),
        ("What to do for a sprain?", "Rest, ice, compress, elevate.", "rule"),
        ("What to do for heatstroke?", "Move to shade and cool the body.", "rule"),
        ("What to do for an unconscious person?", "Call 112 and check breathing.", "rule"),
        ("What to do online if someone bullies you?", "Report and tell a trusted adult.", "rule"),
        ("What to do if you get a phishing message?", "Do not click, report it.", "rule"),
        ("What to do if a stranger asks for your OTP?", "Never share it, hang up.", "rule"),
        ("What to do if you feel unsafe?", "Tell a trusted adult or call 112.", "rule"),
        ("What to do if you are lost?", "Stay calm and ask a police officer or trusted adult.", "rule"),
        ("What to do if a wild animal enters your area?", "Stay away and inform authorities.", "rule"),
        ("What to do if you see a gas leak?", "Open windows, avoid switches, leave and call for help.", "rule"),
        ("What to do if a building shakes?", "Drop, cover, hold.", "rule"),
        ("What to do if a dog chases you?", "Stand still and do not run.", "rule"),
        ("What to do if someone has a seizure?", "Protect the head and do not restrain.", "rule"),
        ("What to do if you touch a hot pan?", "Cool under running water.", "rule"),
        ("What to do if a person is drowning?", "Throw a floating object and call for help.", "rule"),
        ("What to do if you see a fire in a building?", "Raise alarm, exit, call 101.", "rule"),
        ("What to do if a friend shares suicidal thoughts?", "Listen and get an adult or professional help.", "rule"),
        ("What to do if you get cyberbullied?", "Save evidence, report, block.", "rule"),
        ("What to do with expired medicines?", "Dispose safely, do not take.", "rule"),
        ("What to do before cooking food?", "Wash hands and utensils.", "rule"),
        ("What to do if food smells bad?", "Do not eat it.", "rule"),
        ("What to do if you see an open drain?", "Inform authorities and stay away.", "rule"),
        ("What to do during a road accident?", "Call 112 and help safely.", "rule"),
        ("What to do if a wire falls on a car?", "Stay inside and call for help.", "rule"),
        ("What to do if you get a minor cut?", "Clean it and cover with a bandage.", "rule"),
        ("What to do if someone faints?", "Lay them flat, raise legs, call for help.", "rule"),
    ]
    out.extend(rules)
    return out

r"""tg_labels.py — Telegram-Bilder aus den eigenen Kanaelen als Trainingsdaten (15.11.2026).

Anlass: p11x (p8sx + Band-Menschen mit Danbooru-Beleg) lernte "Telegram-Anime-Look = Mensch" — die neuen
Menschen kamen aus den Kanaelen, die KI-Seite kaum. Gegengewicht aus derselben Domaene:

  tg_klicks  echte Review-Klicks des Users (review_log ai_confirmed / kept_as_human, juengste Entscheidung je
             Bild). Ausgeschlossen: Massen-Eintraege (Abstand < 0.5 s zum Vorgaenger, z. B. der Import vom
             06.09.) und Dateien, die es nicht mehr gibt.
  tg_auto    Stichprobe der Auto-Quarantaene (p8sx >= 0.9999, Kanaele\_ai_quarantine), je Kanal gedeckelt.
             Label stammt vom Modell selbst -> nur Domaenen-Ausgleich, im Training schwaecher gewichtet
             (train3 --quelle-faktor tg_auto=...).

Split je Kanal (crc32, 15 % test, 5 % val). Schutz: WD-Tags (SPERRE immer, Figuren/Franchisen bei Rating != general)
wie schutz_wd_figuren.py — aber OHNE Loeschen: das sind Dateien des Users, Treffer stehen nur als "gesperrt" im
Manifest. Pixel-Dubletten von Testbildern raus (bandquellen.dubletten_von).

    python tg_labels.py --stat
    python tg_labels.py --manifest [--auto 3000]
"""
import argparse
import collections
import datetime as dt
import json
import os
import random
import sqlite3
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schutz                                    # noqa: E402
from bandquellen import DB, MODELL, ZIEL as BAND_ZIEL, dubletten_von   # noqa: E402
from pfade import DATASETS, PROJEKT              # noqa: E402

ZIEL_K = f"{DATASETS}/tg_klicks/manifest.jsonl"
ZIEL_A = f"{DATASETS}/tg_auto/manifest.jsonl"
FIGUR_SCHWELLE = 0.75


_HERKUNFT = {}


def _key(p):
    return os.path.normpath(p).lower()


def herkunft(p):
    r"""Quarantaene ist flach — urspruenglichen Pfad aus Kanaele\_quarantaene_verschiebungen.csv holen."""
    if not _HERKUNFT:
        mf = os.path.join(PROJEKT, "Kanaele", "_quarantaene_verschiebungen.csv")
        if os.path.exists(mf):
            for z in open(mf, encoding="utf-8").read().splitlines()[1:]:
                t = z.split(";")
                if len(t) >= 2:
                    _HERKUNFT[_key(t[1])] = t[0]
        _HERKUNFT.setdefault("", "")
    return _HERKUNFT.get(_key(p), p)


def kanal_von(p):
    t = os.path.normpath(herkunft(p)).split(os.sep)
    for w in ("Kanaele", "unbearbeitet"):
        if w in t:
            i = t.index(w)
            return t[i + 1] if i + 1 < len(t) else "?"
    return t[1] if len(t) > 1 else "?"


def split_von(k):
    x = zlib.crc32(f"tg:{k}".encode()) % 20
    return "test" if x < 3 else "val" if x == 3 else "train"


def band_pfade():
    if not os.path.exists(BAND_ZIEL):
        return set()
    return {json.loads(z).get("datei") for z in open(BAND_ZIEL, encoding="utf-8")} - {None}


def klicks():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute("SELECT ts, decision, path FROM review_log WHERE decision IN "
                     "('ai_confirmed','kept_as_human','skipped','kept_ai','neu_bewerten') ORDER BY id").fetchall()
    c.close()
    prev, letzte = None, {}
    for ts, d, p in rows:
        x = dt.datetime.fromisoformat(ts)
        gap = (x - prev).total_seconds() if prev else 99.0
        prev = x
        if d not in ("ai_confirmed", "kept_as_human"):
            letzte.pop(p, None)          # spaeter anders entschieden -> kein Label
            continue
        letzte[p] = None if gap < 0.5 else d
    band = band_pfade()
    out = []
    for p, d in letzte.items():
        if d is None or p in band or "_thumb." in p.lower() or not os.path.exists(p):
            continue
        out.append(dict(datei=p, label=1 if d == "ai_confirmed" else 0, quelle="tg_klicks"))
    return out


def auto(n, ausschluss, seed=0):
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute("SELECT path FROM ai_scores WHERE model_name=? AND score >= 0.9999 AND path LIKE ?",
                     (MODELL, os.path.join(PROJEKT, "Kanaele").replace(os.sep, "/") + "%quarantine%")).fetchall()
    c.close()
    je = collections.defaultdict(list)
    for (p,) in rows:
        if p not in ausschluss and "_thumb." not in p.lower():
            je[kanal_von(p)].append(p)
    rng = random.Random(seed)
    deckel = max(1, n // max(1, len(je)))
    wahl, rest = [], []
    for k in sorted(je):
        lst = sorted(je[k])
        rng.shuffle(lst)
        wahl += lst[:deckel]
        rest += lst[deckel:]
    rng.shuffle(rest)
    wahl += rest[:max(0, n - len(wahl))]
    wahl = [p for p in wahl if os.path.exists(p)]
    return [dict(datei=p, label=1, quelle="tg_auto") for p in wahl[:n]]


def schutz_wd(zeilen):
    from imgutils.tagging import get_wd14_tags

    def eins(i):
        try:
            r, g, ch = get_wd14_tags(zeilen[i]["datei"], model_name="EVA02_Large",
                                     general_threshold=schutz.SCHWELLE, character_threshold=FIGUR_SCHWELLE)
            return i, max(r, key=r.get), g, ch, r
        except Exception:
            return i, None, {}, {}, {}
    n_sp = 0
    with ThreadPoolExecutor(4) as ex:
        for i, rating, g, ch, r in ex.map(eins, range(len(zeilen))):
            e = zeilen[i]
            if rating is None:
                e["grund"] = "nicht lesbar"
                continue
            e["rating"] = rating
            treffer = schutz.gesperrt_text(" ".join(ch).replace("_", " ")) if schutz.figurenregel_gilt(rating) else []
            if schutz.gesperrt_wd(g, r) or treffer:
                zeilen[i] = dict(quelle=e["quelle"], grund="gesperrt")
                n_sp += 1
            if (i + 1) % 500 == 0:
                print(f"  WD {i + 1}/{len(zeilen)}", flush=True)
    return n_sp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stat", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--auto", type=int, default=3000)
    a = ap.parse_args()
    K = klicks()
    A = auto(a.auto, {e["datei"] for e in K} | band_pfade())
    for e in K + A:
        e["kanal"] = kanal_von(e["datei"])
        e["split"] = split_von(e["kanal"])
    for name, Z in (("tg_klicks", K), ("tg_auto", A)):
        print(f"{name}: {len(Z)} Bilder, Label {dict(collections.Counter(e['label'] for e in Z))}, "
              f"{len({e['kanal'] for e in Z})} Kanaele, Split {dict(collections.Counter(e['split'] for e in Z))}")
    if not a.manifest:
        return
    Z = K + A
    dub, n_t = dubletten_von([e["datei"] for e in Z])
    print(f"Dubletten von Testbildern: {len(dub)} (gegen {n_t})", flush=True)
    for e in Z:
        if e["datei"] in dub:
            e["grund"] = "dublette_test"
    offen = [e for e in Z if not e.get("grund")]
    n_sp = schutz_wd(offen)
    print(f"Schutz (WD): {n_sp} gesperrt", flush=True)
    for ziel, q in ((ZIEL_K, "tg_klicks"), (ZIEL_A, "tg_auto")):
        os.makedirs(os.path.dirname(ziel), exist_ok=True)
        with open(ziel, "w", encoding="utf-8") as f:
            for e in [e for e in Z if e.get("quelle") == q and e.get("grund") == "dublette_test"] + \
                     [e for e in offen if e.get("quelle") == q]:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print("->", ziel)


if __name__ == "__main__":
    main()

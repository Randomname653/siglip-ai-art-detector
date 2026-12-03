r"""ki_abgleich.py — (01.12.2026) KI-Belege ohne Netz: Kanal-Bilder, die Pixel-Dubletten lokaler KI-Datensaetze sind.

KI-Seite (alle schon lokal, beim Download per schutz.py gefiltert):
  Ai Only, aibooru, civitai, civitai_stil, midjourney_felix, midjourney_v6_scrape, nijijourney_p1atdev, diffusiondb
  (Generator-/KI-Booru-Herkunft = harter Beleg) und telegram_ki (Exporte reiner KI-Kanaele = weicherer Beleg,
  eigene Stufe).
Kanal-Seite: Satz "neu" aus kanal_index.py (alle Kanal-Bilder ab 08/2022 + ohne Datum).
Treffer: 32-px-Kosinus >= 0,97 UND Feinpruefung 128 px (zeitindex.bearbeitet). Gegenprobe wie ki_dubletten:
belegte Menschen (Danbooru-Beleg, Zeit-Alibi, echter Mensch-Klick) zaehlen als Konflikt und fliegen raus.

    python ki_abgleich.py --index      Fingerabdruecke der KI-Datensaetze (Satz "kidaten")
    python ki_abgleich.py --abgleich   -> <DATASETS>/zeitindex/ki_lokal.json
"""
import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfade import DATASETS, PROJEKT              # noqa: E402
from zeitindex import ORDNER, bearbeitet, daumen_rechnen, laden   # noqa: E402

HART = ("Ai Only", "aibooru", "civitai", "civitai_stil", "midjourney_felix", "midjourney_v6_scrape",
        "nijijourney_p1atdev", "diffusiondb")
WEICH = ("telegram_ki",)
SCHWELLE = 0.97


def n(p):
    return os.path.normcase(os.path.normpath(p))


def index():
    out = []
    for q in HART + WEICH:
        for w, _, fs in os.walk(f"{DATASETS}/{q}"):
            for f in fs:
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) and "_thumb." not in f.lower():
                    out.append(dict(pfad=os.path.join(w, f), quelle=q,
                                    kanal=os.path.relpath(w, f"{DATASETS}/{q}").split(os.sep)[0] if q in WEICH else ""))
    json.dump(out, open(f"{ORDNER}/kidaten.json", "w", encoding="utf-8"), ensure_ascii=False)
    print(f"KI-Datensaetze: {len(out)} {dict(collections.Counter(e['quelle'] for e in out))}", flush=True)
    daumen_rechnen("kidaten", [e["pfad"] for e in out], threads=6)
    print("FERTIG index", flush=True)


def mensch_menge():
    import sqlite3
    import datetime as dt
    from bandquellen import ZIEL
    m = set()
    for z in open(ZIEL, encoding="utf-8"):
        e = json.loads(z)
        if e.get("datei") and not e.get("grund") and e["label"] == 0:
            m.add(n(e["datei"]))
    try:
        m |= {n(e["pfad"]) for e in json.load(open(os.path.join(PROJEKT, "zeit_alibi.json"), encoding="utf-8"))}
    except OSError:
        pass
    c = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    prev, k = None, {}
    for ts, d, p in c.execute("SELECT ts, decision, path FROM review_log ORDER BY id"):
        x = dt.datetime.fromisoformat(ts)
        gap = (x - prev).total_seconds() if prev else 99.0
        prev = x
        if d in ("ai_confirmed", "kept_as_human"):
            k[n(p)] = None if gap < 0.5 else d
        elif d in ("skipped", "kept_ai", "neu_bewerten", "muell"):
            k.pop(n(p), None)
    c.close()
    return m | {q for q, d in k.items() if d == "kept_as_human"}


def abgleich():
    import torch
    L = json.load(open(f"{ORDNER}/neu.json", encoding="utf-8"))
    K = json.load(open(f"{ORDNER}/kidaten.json", encoding="utf-8"))
    XL = laden("neu", len(L))
    XK = laden("kidaten", len(K))
    okK = np.flatnonzero(np.abs(XK.astype(np.float32)).sum(1) > 0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tk = torch.from_numpy(XK[okK]).to(dev, torch.float16 if dev == "cuda" else torch.float32)
    best = np.full(len(L), -1.0, np.float32)
    wer = np.full(len(L), -1, np.int64)
    for a in range(0, len(L), 10000):
        tl = torch.from_numpy(XL[a:a + 10000]).to(dev, tk.dtype)
        for b in range(0, len(tk), 50000):
            C = tl @ tk[b:b + 50000].T
            v, j = C.max(1)
            v, j = v.float().cpu().numpy(), j.cpu().numpy() + b
            neu = v > best[a:a + 10000]
            best[a:a + 10000][neu], wer[a:a + 10000][neu] = v[neu], okK[j[neu]]
        if a % 200000 == 0:
            print(f"  {min(a + 10000, len(L))}/{len(L)}", flush=True)
    del tk
    ok = np.abs(XL[:, :8].astype(np.float32)).sum(1) > 0
    kand = np.flatnonzero(ok & (best >= SCHWELLE))
    print(f"Kandidaten >= {SCHWELLE}: {len(kand)}", flush=True)
    with ThreadPoolExecutor(8) as ex:
        flags = list(ex.map(lambda i: bearbeitet(L[i], K[wer[i]]["pfad"]), kand))
    echt = [i for i, f in zip(kand, flags) if not f]
    M = mensch_menge()
    konf = [i for i in echt if n(L[i]) in M]
    gut = [i for i in echt if n(L[i]) not in M]
    import sqlite3
    c = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    sys.path.insert(0, PROJEKT)
    p8 = {}
    for p, s in c.execute("SELECT path, score FROM ai_scores WHERE model_name='sig2:p8sx_v1'"):
        p8[n(p)] = s
    c.close()
    out = [dict(pfad=L[i], ki_pfad=K[wer[i]]["pfad"], quelle=K[wer[i]]["quelle"], ki_kanal=K[wer[i]]["kanal"],
                kosinus=round(float(best[i]), 4), p8sx=p8.get(n(L[i]))) for i in gut]
    json.dump(out, open(f"{ORDNER}/ki_lokal.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump([dict(pfad=L[i], ki_pfad=K[wer[i]]["pfad"]) for i in konf],
              open(f"{ORDNER}/ki_lokal_konflikt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"bearbeitet {sum(flags)}, Konflikt mit belegtem Menschen {len(konf)}, KI-Treffer {len(out)}")
    print("je Quelle:", dict(collections.Counter(e["quelle"] for e in out)))
    def stufe(s):
        return "ohne Score" if s is None else ("<0,3" if s < .3 else "0,3-0,5" if s < .5 else "Band" if s < .9999 else ">=0,9999")
    print("je p8sx:", dict(collections.Counter(stufe(e["p8sx"]) for e in out)))
    kan = collections.Counter(os.path.relpath(e["pfad"], os.path.join(PROJEKT, "Kanaele")).split(os.sep)[0] for e in out)
    print("Top-Kanaele:", kan.most_common(10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--abgleich", action="store_true")
    a = ap.parse_args()
    if a.index:
        index()
    if a.abgleich:
        abgleich()


if __name__ == "__main__":
    main()

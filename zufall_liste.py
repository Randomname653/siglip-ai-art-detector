r"""zufall_liste.py — (02.12.2026) Zufallsstichprobe aus dem offenen Band fuer einen UNVERZERRTEN Testsatz.

Anlass: Die alten 179 Klicks haben nur 46 KI -> AUC-Unterschiede < ~0,03 sind nicht von Rauschen zu trennen.
Klicks seit v3 folgen dem Ranking (verzerrt). Diese Liste zieht gleichverteilt aus dem offenen Band, ohne Ranking.

Ausgeschlossen: schon im review_log (jede Entscheidung, per Dateiname), Datei fehlt (verschoben/entschieden),
Trainingsbelege (Band-Belege, Pixiv-Anreicherung, im_band, band_extra), Zeit-Alibi und KI-Dublette (Produktion
entscheidet die automatisch).

    python zufall_liste.py [--n 400]
    -> <DATASETS>/zufall_review/liste.json ; Review: imagesort.py ai-cleanup --input <PROJEKT>/Kanaele --liste <json>
"""
import argparse
import collections
import json
import os
import random
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import band_extra                                         # noqa: E402
from band_kopf import belege                              # noqa: E402
from band_merkmale import LISTE as BAND_LISTE             # noqa: E402
from band_pixiv_test import NEU, n                        # noqa: E402
from pfade import DATASETS, PROJEKT                       # noqa: E402

AUS = f"{DATASETS}/zufall_review"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    band = json.load(open(BAND_LISTE, encoding="utf-8"))
    c = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    gesehen = {n(p) for (p,) in c.execute("SELECT path FROM review_log")}
    c.close()
    B, alle_b = belege()
    raus = {n(p) for p in alle_b} | {n(p) for p in B}
    for f in (f"{band_extra.ORDNER}/im_band.json", band_extra.LISTE, NEU):
        if os.path.exists(f):
            raus |= {n(e.get("datei") or e.get("pfad") or "") for e in json.load(open(f, encoding="utf-8"))}
    for f in ("zeit_alibi.json", "ki_dublette.json"):
        p = os.path.join(PROJEKT, f)
        if os.path.exists(p):
            raus |= {n(e["pfad"]) for e in json.load(open(p, encoding="utf-8"))}
    z = collections.Counter()
    kand = []
    for e in band:
        k = n(e["pfad"])
        if k in gesehen:
            z["schon_geklickt"] += 1
        elif k in raus:
            z["beleg_oder_auto"] += 1
        elif not os.path.exists(e["pfad"]):
            z["datei_weg"] += 1
        else:
            kand.append(e)
    random.Random(20261202).shuffle(kand)
    wahl = [dict(pfad=e["pfad"], kanal=e.get("kanal"), topf="zufall", p8sx=e.get("p8sx")) for e in kand[:a.n]]
    os.makedirs(AUS, exist_ok=True)
    ziel = f"{AUS}/liste.json"
    if os.path.exists(ziel):
        os.replace(ziel, f"{AUS}/liste_{int(time.time())}.json")
    json.dump(wahl, open(ziel, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Band {len(band)}: {dict(z)}, Kandidaten {len(kand)} -> {len(wahl)} gezogen, "
          f"{len({e['kanal'] for e in wahl})} Kanaele -> {ziel}")


if __name__ == "__main__":
    main()

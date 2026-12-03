r"""anreichern_band.py — (30.11.2026) Quellen-Anreicherung (Pixiv/e621/Gelbooru/DA/...) fuer alle Band-Bilder nachholen.

Ruft imagesort.quelle_aus_cache(p, anreichern=True) fuer jedes Band-Bild mit vorhandener Quellensuche auf
(iqdb_lookup/source_lookup). Online-Abfragen macht imagesort selbst (je URL einmal, 1 s je Host), Ergebnisse
landen in features.db. Fortsetzbar: erledigte Pfade in <DATASETS>/band_merkmale/angereichert.txt.

    python anreichern_band.py            nachholen
    python anreichern_band.py --bericht  KI-Belege je Quelle zaehlen (nur Cache)
"""
import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfade import DATASETS, PROJEKT              # noqa: E402

sys.path.insert(0, PROJEKT)
LISTE = f"{DATASETS}/band_merkmale/pfade.json"
ERLEDIGT = f"{DATASETS}/band_merkmale/angereichert.txt"


def bericht(I):
    L = json.load(open(LISTE, encoding="utf-8"))
    icache, scache = I.IqdbCache(), I.SourceCache()
    z = collections.Counter()
    try:
        for e in L:
            tr = I.quelle_aus_cache(e["pfad"], icache, scache)
            if not tr:
                z["ohne Suche"] += 1
                continue
            kurz = I.quelle_urteil(tr)[0]
            if kurz == "ki_beleg":
                gut = [r for r in tr if r.get("similarity", 0) >= I.SAUCENAO_TRUST_SIMILARITY]
                q = ("pixiv" if any(r.get("pixiv_ai") == 2 for r in gut) else
                     next((r["ki_quelle"] for r in gut if r.get("ki_quelle") and r.get("ai_verdict") in ("ai", "mixed")),
                          "danbooru"))
                z[f"ki_beleg:{q}"] += 1
            else:
                z[kurz] += 1
    finally:
        icache.close()
        scache.close()
    for k, v in sorted(z.items(), key=lambda kv: -kv[1]):
        print(f"  {v:6d}  {k}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bericht", action="store_true")
    a = ap.parse_args()
    import imagesort as I
    if a.bericht:
        return bericht(I)
    L = json.load(open(LISTE, encoding="utf-8"))
    fertig = set(open(ERLEDIGT, encoding="utf-8").read().splitlines()) if os.path.exists(ERLEDIGT) else set()
    icache, scache = I.IqdbCache(), I.SourceCache()
    t0, n = time.time(), 0
    try:
        with open(ERLEDIGT, "a", encoding="utf-8") as f:
            for i, e in enumerate(L, 1):
                p = e["pfad"]
                if p in fertig or not os.path.exists(p):
                    continue
                if icache.get(p) is not None or scache.get(p) is not None:
                    try:
                        I.quelle_aus_cache(p, icache, scache, anreichern=True)
                        n += 1
                    except Exception as ex:
                        print(f"  Fehler {type(ex).__name__}: {os.path.basename(p)}", flush=True)
                        continue
                f.write(p + "\n")
                if i % 500 == 0:
                    f.flush()
                    print(f"  {i}/{len(L)}  angereichert {n}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    finally:
        icache.close()
        scache.close()
    print("FERTIG", flush=True)
    bericht(I)


if __name__ == "__main__":
    main()

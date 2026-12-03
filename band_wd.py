r"""band_wd.py — (16.11.2026) WD-Schutzpruefung fuer das neue Band-Manifest (markiert nur, loescht nichts).

Bilder, die schon im Pack p12z liegen, uebernehmen dessen WD-Ergebnis; nur neue Bilder werden getaggt.
Ergebnis: <DATASETS>/bandquellen/wd_gesperrt.json (Liste der gesperrten Dateien, kleingeschrieben).

    python band_wd.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bandquellen import ZIEL                     # noqa: E402
from lesen import DATEN, Pack                    # noqa: E402
from tg_labels import schutz_wd                  # noqa: E402

AUS = os.path.join(os.path.dirname(ZIEL), "wd_gesperrt.json")


def main():
    Z = [json.loads(z) for z in open(ZIEL, encoding="utf-8")]
    Z = [e for e in Z if not e.get("grund")]
    p = Pack("p12z")
    wd = np.load(os.path.join(DATEN, "p12z_wd.npz"))["gesperrt"]
    bekannt = {(z.get("src") or "").lower(): bool(g) for z, g in zip(p.m, wd)}
    gesperrt = {e["datei"].lower() for e in Z if bekannt.get(e["datei"].lower())}
    neu = [dict(datei=e["datei"], quelle="band") for e in Z if e["datei"].lower() not in bekannt]
    print(f"{len(Z)} Eintraege, {len(Z) - len(neu)} aus p12z bekannt ({len(gesperrt)} gesperrt), {len(neu)} neu zu taggen",
          flush=True)
    namen = [x["datei"] for x in neu]          # schutz_wd ersetzt gesperrte Zeilen und verliert dabei "datei"
    n = schutz_wd(neu)
    gesperrt |= {d.lower() for d, z1 in zip(namen, neu) if z1.get("grund") in ("gesperrt", "nicht lesbar")}
    json.dump(sorted(gesperrt), open(AUS, "w", encoding="utf-8"))
    print(f"neu gesperrt {n}; gesamt gesperrt {len(gesperrt)} -> {AUS}", flush=True)


if __name__ == "__main__":
    main()

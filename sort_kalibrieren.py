r"""sort_kalibrieren.py — choose the production sorter's decision rule on the owner's gold labels.

Input: the cross-validated probabilities of sort_basis.py (daten/sort_basis_P_<variante>.npy, gold round 1, one vote
per distinct image). Rule: nsfw if P(nsfw) >= t2, sketchy if P(sketchy)+P(nsfw) >= t1, else sfw; review if the
model's highest probability is below review_conf. Grid search; for each review share (0/10/20/30 %) the setting
with the best agreement among those with at most --harmlos "too harmless" (reviewed images count as correct).
The chosen default (--review-anteil) is written to daten/sort_kalibrierung.json (t1, t2, review_conf, variante).

    python sort_kalibrieren.py [--variante mit_fotos] [--review-anteil 0.2] [--harmlos 0.03]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402

KALIB = os.path.join(DATEN, "sort_kalibrierung.json")


def auswerten(P, y, t1, t2, conf):
    k = np.where(P[:, 2] >= t2, 2, np.where(P[:, 1] + P[:, 2] >= t1, 1, 0))
    rev = P.max(1) < conf          # Sicherheit wie in sortierer.entscheide

    pr = np.where(rev, y, k)
    return float(np.mean(pr == y)), float(np.mean(pr < y)), float(np.mean(pr > y)), float(np.mean(rev))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variante", default="mit_fotos")
    ap.add_argument("--review-anteil", type=float, default=0.2)
    ap.add_argument("--harmlos", type=float, default=0.03)
    ap.add_argument("--suffix", default="", help="wie bei sort_basis.py (z. B. _r3)")
    a = ap.parse_args()
    P = np.load(os.path.join(DATEN, f"sort_basis_P_{a.variante}{a.suffix}.npy"))
    cv = np.load(os.path.join(DATEN, "sort_gold_cv2.npz"))
    y = cv["y"]
    assert len(y) == len(P)
    raster = [(t1, t2, c) for t1 in np.geomspace(0.03, 0.8, 18) for t2 in np.geomspace(0.01, 0.7, 18)
              for c in np.r_[0.0, np.linspace(0.4, 0.98, 30)]]
    werte = [(t1, t2, c) + auswerten(P, y, t1, t2, c) for t1, t2, c in raster]
    beste = {}
    print(f"{a.variante}: {len(y)} Gold-Bilder; höchstens {a.harmlos:.1%} zu harmlos\n")
    print(f"{'Review':>8}{'Übereinst.':>12}{'zu harmlos':>12}{'zu streng':>11}{'Review ist':>12}   t1 / t2 / conf")
    for ziel in (0.0, 0.1, 0.2, 0.3):
        ok = [w for w in werte if w[4] <= a.harmlos + 1e-9 and w[6] <= ziel + 0.02]
        if not ok:
            print(f"{ziel:>7.0%}   (keine Einstellung erfüllt die Grenze)")
            continue
        w = max(ok, key=lambda w: w[3])
        beste[ziel] = w
        print(f"{ziel:>7.0%}{w[3]:>12.1%}{w[4]:>12.1%}{w[5]:>11.1%}{w[6]:>12.1%}   "
              f"{w[0]:.2f} / {w[1]:.2f} / {w[2]:.2f}")
    wahl = beste.get(a.review_anteil) or (beste[max(beste)] if beste else None)
    if wahl is None:
        print("keine Einstellung gewählt")
        return
    kal = json.load(open(KALIB, encoding="utf-8")) if os.path.exists(KALIB) else {}
    kal.update({"t1": round(float(wahl[0]), 3), "t2": round(float(wahl[1]), 3), "review_conf": round(float(wahl[2]), 3),
                "variante": a.variante, "gemessen": {"uebereinstimmung": wahl[3], "zu_harmlos": wahl[4],
                                                     "zu_streng": wahl[5], "review_anteil": wahl[6],
                                                     "gold_bilder": int(len(y))}})
    if not str(kal.get("kopf", "")).startswith("sort_v"):     # nachtrainierte Koepfe (sort_train.py) behalten
        kal["kopf"] = f"sort_kopf_{a.variante}{a.suffix}"
    json.dump(kal, open(KALIB, "w", encoding="utf-8"), indent=1)
    print(f"\n-> {KALIB}: t1={kal['t1']}, t2={kal['t2']}, review_conf={kal['review_conf']}")


if __name__ == "__main__":
    main()

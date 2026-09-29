r"""sort_gold_vergleich.py — how well does the existing sorting (the sfw/sketchy/nsfw folder an image lies in, mostly
decided by the old automatic sorter) match the owner's gold labels (sort_gold.py)?

    python sort_gold_vergleich.py
"""
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402

KL = ("sfw", "sketchy", "nsfw")


def ordner_label(p):
    teile = os.path.normpath(p).split(os.sep)
    for t in reversed(teile[:-1]):
        if t in KL:
            return t
    return None


def main():
    c = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    cm = np.zeros((3, 3), int)
    for p, lab in c.execute("SELECT path, label FROM gold"):
        o = ordner_label(p)
        if o:
            cm[KL.index(lab), KL.index(o)] += 1
    print("Zeile = Gold-Label des Users, Spalte = Ordner der bisherigen (meist automatischen) Sortierung")
    print(f"{'':<9}" + "".join(f"{k:>16}" for k in KL))
    for k in range(3):
        print(f"{KL[k]:<9}" + "".join(f"{cm[k, j]:6d} ({cm[k, j] / max(1, cm[k].sum()):5.1%})" for j in range(3))
              + f"   n={cm[k].sum()}")
    n = cm.sum()
    print(f"\nUebereinstimmung {np.trace(cm) / n:.1%}  |  zu harmlos einsortiert "
          f"{sum(cm[i, j] for i in range(3) for j in range(i)) / n:.1%}  |  zu streng "
          f"{sum(cm[i, j] for i in range(3) for j in range(i + 1, 3)) / n:.1%}")


if __name__ == "__main__":
    main()

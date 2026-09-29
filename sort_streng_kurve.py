r"""sort_streng_kurve.py — trade-off "agreement with the owner" vs. "too harmless" for the CV probabilities of
sort_gold_eval.py (sort_gold_cv.npz). Decision: nsfw if P(nsfw) >= t2, else sketchy if P(sketchy)+P(nsfw) >= t1,
else sfw. Prints the best agreement for each ceiling on "too harmless".

    python sort_streng_kurve.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402


def streng(P, t1, t2):
    return np.where(P[:, 2] >= t2, 2, np.where(P[:, 1] + P[:, 2] >= t1, 1, 0))


def main():
    z = np.load(os.path.join(DATEN, "sort_gold_cv.npz"))
    y = z["y"]
    for name, P in (("A+", z["pA"]), ("C+", z["pC"]), ("A+C+", (z["pA"] + z["pC"]) / 2)):
        punkte = [(np.mean(streng(P, t1, t2) < y), np.mean(streng(P, t1, t2) == y), np.mean(streng(P, t1, t2) > y),
                   t1, t2) for t1 in np.geomspace(0.005, 0.7, 40) for t2 in np.geomspace(0.005, 0.8, 40)]
        print(name)
        for grenze in (0.075, 0.05, 0.03, 0.022, 0.015, 0.01, 0.005):
            ok = [pt for pt in punkte if pt[0] <= grenze + 1e-9]
            if ok:
                h, u, s, t1, t2 = max(ok, key=lambda pt: pt[1])
                print(f"   zu harmlos <= {grenze:5.1%}: Übereinstimmung {u:6.1%}   zu streng {s:5.1%}   "
                      f"(t1={t1:.3f}, t2={t2:.3f})")


if __name__ == "__main__":
    main()

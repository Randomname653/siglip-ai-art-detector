r"""sort_mit_review.py — fair comparison including the review loop: the least confident x % of images go to the owner
(counted as correct), the rest is sorted automatically. For each review share: agreement and "too harmless" over ALL
images. Old models (WD-tag LR, *.joblib) vs. new (SigLIP A, A+C; round-1 CV probabilities of sort_gold_eval2.py).
Optionally with a strictness bias for the automatic part (t1/t2 as in sort_streng_kurve.py).

    python sort_mit_review.py
"""
import collections
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lesen import DATEN                          # noqa: E402
from sort_alt_modelle import probas              # noqa: E402
from sort_pilot import KL                        # noqa: E402
from sort_streng_kurve import streng             # noqa: E402

ANTEILE = (0.0, 0.1, 0.2, 0.3)


def mit_review(P, y, anteil, t1=None, t2=None):
    pred = P.argmax(1) if t1 is None else streng(P, t1, t2)
    sicher = P.max(1)
    n_rev = int(round(anteil * len(y)))
    rev = np.argsort(sicher)[:n_rev]
    pr = pred.copy()
    pr[rev] = y[rev]
    return float(np.mean(pr == y)), float(np.mean(pr < y))


def main():
    import imagesort as I
    g = np.load(os.path.join(DATEN, "sort_gold_merkmale.npz"))
    gruppe = json.load(open(os.path.join(DATEN, "sort_gold_gruppen.json"), encoding="utf-8"))
    p1 = [str(p) for p in g["pfade"]]
    grp = collections.defaultdict(list)
    for i, p in enumerate(p1):
        grp[gruppe[p]].append(i)
    rep = [v[0] for v in grp.values()]
    cv = np.load(os.path.join(DATEN, "sort_gold_cv2.npz"))
    y = cv["y"]
    f1 = [json.loads(str(g["tags"][i])) for i in rep]
    kandidaten = {"neu A (SigLIP)": cv["pA12"], "neu A+C": (cv["pA12"] + cv["pC12"]) / 2}
    for f in sorted(glob.glob(os.path.join(os.path.dirname(I.__file__), "*.joblib"))):
        n = os.path.splitext(os.path.basename(f))[0]
        if "loona" in n:
            continue
        kandidaten[f"alt {n.replace('random_unsorted_stuff_', 'random_')}"] = probas(I.Model.load(f), f1)
    print(f"{len(y)} Gold-Bilder (Runde 1). Spalten: Review-Anteil -> Übereinstimmung / zu harmlos\n")
    print(f"{'Modell':<22}" + "".join(f"{f'{int(a * 100)} % Review':>22}" for a in ANTEILE))
    for name, P in kandidaten.items():
        zeile = [mit_review(P, y, a) for a in ANTEILE]
        print(f"{name:<22}" + "".join(f"{u:>12.1%} / {h:5.1%}" for u, h in zeile))
    print("\nmit Strenge-Verschiebung (t1=0.42, t2=0.05) im automatischen Teil:")
    for name, P in kandidaten.items():
        zeile = [mit_review(P, y, a, 0.42, 0.05) for a in ANTEILE]
        print(f"{name:<22}" + "".join(f"{u:>12.1%} / {h:5.1%}" for u, h in zeile))


if __name__ == "__main__":
    main()

r"""fusion_probe.py — (15.11.2026) Spaete Fusion: je Rueckgrat eine eigene Probe, am Ende Logits mitteln.

Rueckgrate auf denselben nativen Ausschnitten: SigLIP-2 Schicht 12 (Mittel), DINOv2-L Schicht 16 (CLS+Mittel),
DINOv3-L Schicht --d3 (CLS+Mittel). Training: Band-Danbooru + Klick-Falten, Mensch-Klicks x0, KI-Klicks x1
(bester Befund aus oof_klicks/gewichte_test). Kanal-getrennt Out-of-Fold. Vergleich: Einzel, Verkettung
(fruehe Fusion), Logit-Mittel (spaete Fusion) aller Paare und aller drei.

    python fusion_probe.py [--d3 16]
"""
import argparse
import itertools
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dino3_probe import datei                    # noqa: E402
from nativ8 import AUS, AUS_IDX, BAND, BL, DIM, KLICK, Pack   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d3", type=int, default=16)
    ap.add_argument("--wm", type=float, default=0.0, help="Gewicht Mensch-Klicks")
    ap.add_argument("--wk", type=float, default=1.0, help="Gewicht KI-Klicks")
    a = ap.parse_args()
    p = Pack("p12z")
    F8 = np.load(AUS, mmap_mode="r")
    z = np.load(AUS_IDX)
    idx, nc = z["idx"], z["ncrop"]
    z3 = np.load(datei("facebook/dinov3-vitl16-pretrain-lvd1689m"))
    assert (z3["idx"] == idx).all()
    sch, d3 = list(z3["schichten"]), int(z3["d"])
    i3 = sch.index(a.d3)
    ok = (nc > 0) & z3["gut"]
    q, y, g = p.quelle[idx], p.label[idx].astype(int), p.grp[idx]
    b = np.flatnonzero(np.isin(q, BAND) & ok)
    k = np.flatnonzero(np.isin(q, KLICK) & ok)
    yb, yk, gk = y[b], y[k], g[k]

    def m8(rows, namen):
        cols = np.r_[tuple(np.arange(DIM)[BL[n]] for n in namen)]
        return np.stack([F8[r, :nc[r]][:, cols].astype(np.float32).mean(0) for r in rows])

    R = {"SigLIP12": (m8(b, ["sig12_mean"]), m8(k, ["sig12_mean"])),
         "DINOv2-16": (m8(b, ["dino16_cls", "dino16_mean"]), m8(k, ["dino16_cls", "dino16_mean"])),
         f"DINOv3-{a.d3}": (z3["F"][b][:, i3 * 2 * d3:(i3 + 1) * 2 * d3], z3["F"][k][:, i3 * 2 * d3:(i3 + 1) * 2 * d3])}
    falten = list(GroupKFold(5).split(np.zeros(len(yk)), yk, gk))

    def oof_logits(Xb, Xk):
        s = np.zeros(len(yk))
        for tr, te in falten:
            yt = np.r_[yb, yk[tr]]
            sw = np.r_[np.ones(len(yb)), np.where(yk[tr] == 1, a.wk, a.wm)].astype(float)
            keep = sw > 0
            Xt, yt, sw = np.r_[Xb, Xk[tr]][keep], yt[keep], sw[keep]
            for c_ in (0, 1):
                sw[yt == c_] *= len(yt) / (2 * sw[yt == c_].sum() / sw.mean())
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
            m.fit(Xt, yt, logisticregression__sample_weight=sw)
            s[te] = m.decision_function(Xk[te])
        return s

    L = {n: oof_logits(*x) for n, x in R.items()}
    print(f"Klicks {len(yk)} ({int((yk == 0).sum())} M); Mensch-Klicks x{a.wm}, KI-Klicks x{a.wk}\n")
    for n, s in L.items():
        print(f"  {n:<34} {roc_auc_score(yk, s):.3f}")
    namen = list(R)
    for r in (2, 3):
        for kombi in itertools.combinations(namen, r):
            spaet = np.mean([(L[n] - L[n].mean()) / L[n].std() for n in kombi], 0)
            frueh = oof_logits(np.c_[tuple(R[n][0] for n in kombi)], np.c_[tuple(R[n][1] for n in kombi)])
            print(f"  {' + '.join(kombi):<34} spaet {roc_auc_score(yk, spaet):.3f}   frueh {roc_auc_score(yk, frueh):.3f}", flush=True)


if __name__ == "__main__":
    main()

r"""oof_klicks.py — (15.11.2026) Bringen die User-Klicks im TRAINING etwas? Kanal-getrenntes Out-of-Fold.

Klicks in 5 kanal-disjunkte Falten (GroupKFold nach Kanalgruppe). Je Falte: Probe auf Band-Danbooru + 4 Klick-
Falten (Klicks mit Faktor w gewichtet), gemessen auf der 5. Falte; OOF-AUC ueber alle Klicks. Zum Vergleich:
nur Danbooru (Transfer) und nur Klicks (ohne Danbooru). Merkmale aus nativ8 (je Ausschnitt), Bild-Mittel ueber
alle bzw. nur die 4 kantenreichsten Ausschnitte.

    python oof_klicks.py
"""
import os
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nativ8 import AUS, AUS_IDX, BAND, BL, DIM, KLICK, Pack   # noqa: E402

p = Pack("p12z")
F = np.load(AUS, mmap_mode="r")
z = np.load(AUS_IDX)
idx, nc = z["idx"], z["ncrop"]
q, y, g = p.quelle[idx], p.label[idx].astype(int), p.grp[idx]
b = np.flatnonzero(np.isin(q, BAND) & (nc > 0))
k = np.flatnonzero(np.isin(q, KLICK) & (nc > 0))
yb, yk, gk = y[b], y[k], g[k]
print(f"Klicks {int((yk == 0).sum())} M / {int((yk == 1).sum())} KI, {len(set(gk))} Kanalgruppen\n")


def X(rows, namen, top=None):
    cols = np.r_[tuple(np.arange(DIM)[BL[n]] for n in namen)]
    return np.stack([F[r, :(min(nc[r], top) if top else nc[r])][:, cols].astype(np.float32).mean(0) for r in rows])


def lr(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000))


def oof(Xb, Xk, w, c, mit_band=True):
    s = np.zeros(len(yk))
    for tr, te in GroupKFold(5).split(Xk, yk, gk):
        if mit_band:
            Xt, yt = np.r_[Xb, Xk[tr]], np.r_[yb, yk[tr]]
            sw = np.r_[np.ones(len(yb)), np.full(len(tr), w)]
        else:
            Xt, yt, sw = Xk[tr], yk[tr], np.ones(len(tr))
        # Klassen ausgleichen (wie class_weight=balanced), dann Quelle gewichten
        for c_ in (0, 1):
            sw[yt == c_] *= len(yt) / (2 * sw[yt == c_].sum() / sw.mean())
        m = lr(c)
        m.fit(Xt, yt, logisticregression__sample_weight=sw)
        s[te] = m.predict_proba(Xk[te])[:, 1]
    return roc_auc_score(yk, s)


for name, bl in [("DINO16 cls+mean", ["dino16_cls", "dino16_mean"]),
                 ("SigLIP12 mean + DINO16 cls+mean", ["sig12_mean", "dino16_cls", "dino16_mean"])]:
    for top in (None, 4):
        Xb, Xk = X(b, bl, top), X(k, bl, top)
        t = "alle Crops" if top is None else "Top-4"
        m = lr(0.01).fit(Xb, yb, logisticregression__sample_weight=np.where(yb == 1, (yb == 0).sum() / (yb == 1).sum(), 1.0))
        print(f"{name} [{t}]  nur Danbooru -> Klicks: {roc_auc_score(yk, m.predict_proba(Xk)[:, 1]):.3f}   "
              f"nur Klicks OOF: {oof(Xb, Xk, 1, 0.01, False):.3f}", flush=True)
        for w in (1, 3, 10):
            print(f"    Danbooru + Klicks x{w:<3} OOF: " + "  ".join(f"C={c}: {oof(Xb, Xk, w, c):.3f}" for c in (0.003, 0.01, 0.03)),
                  flush=True)

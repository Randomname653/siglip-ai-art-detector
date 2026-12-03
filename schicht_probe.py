r"""schicht_probe.py — Diagnosen D1/D5 (15.11.2026): steckt die Mensch/KI-Information im Band in den Merkmalen?

Anders als p11/p12 (Band-Material in 580k allgemeine Trainingsbilder gemischt) wird hier ein einfacher Probe-
Klassifikator NUR auf belegten Band-Bildern trainiert und per GroupKFold (Kuenstler bzw. Kanal) gemessen — je
Schicht, je Rueckgrat (SigLIP-2-Mitte, DINOv2-L-Mitte), und kombiniert. Liegt keine Variante deutlich ueber
~0,6, ist die Information in diesen eingefrorenen Merkmalen nicht vorhanden.

Mengen (Pack p12z, WD-gesperrte raus, Auto-Quarantaene raus — deren Label stammt vom Modell):
  band    Telegram-Band-Bilder mit Danbooru-Beleg (Mensch: Original vor 2022 / Kuenstler-Alibi; KI: KI-Tag)
  klicks  echte Review-Klicks des Users

    python schicht_probe.py [--pack p12z] [--c 0.05]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402

RG = {"siglip_mid": (5, 1152), "dino_mid": (5, 1024)}


def probe(X, y, g, c):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
        m.fit(X[tr], y[tr])
        p[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="p12z")
    ap.add_argument("--c", type=float, default=0.05)
    a = ap.parse_args()
    p = Pack(a.pack)
    wd = np.load(os.path.join(DATEN, f"{a.pack}_wd.npz"))
    E = {}
    ok = p.ok & ~wd["gesperrt"]
    for r in RG:
        E[r] = np.load(os.path.join(DATEN, f"emb_{r}_{a.pack}.npy"), mmap_mode="r")
        ok &= np.load(os.path.join(DATEN, f"emb_{r}_{a.pack}_ok.npy"))
    mengen = {"band (Danbooru-Beleg)": np.isin(p.quelle, ["bandquellen", "bandquellen_ki"]),
              "klicks (User)": np.isin(p.quelle, ["tg_klick_mensch", "tg_klick_ki"])}
    for name, mq in mengen.items():
        i = np.flatnonzero(ok & mq)
        y = p.label[i].astype(int)
        g = p.grp[i]
        print(f"\n== {name}: {int((y == 0).sum())} Menschen, {int((y == 1).sum())} KI, {len(set(g))} Gruppen", flush=True)
        voll = {}
        for r, (n, d) in RG.items():
            X = np.asarray(E[r][i], np.float32)
            voll[r] = X
            werte = [probe(X[:, s * d:(s + 1) * d], y, g, a.c) for s in range(n)]
            print(f"  {r:<11} je Schicht: " + "  ".join(f"{w:.3f}" for w in werte)
                  + f"   | alle Schichten {probe(X, y, g, a.c):.3f}", flush=True)
        print(f"  SigLIP + DINOv2 zusammen: {probe(np.c_[voll['siglip_mid'], voll['dino_mid']], y, g, a.c):.3f}", flush=True)


if __name__ == "__main__":
    main()

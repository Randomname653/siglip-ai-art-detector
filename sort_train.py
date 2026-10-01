r"""sort_train.py — (re)train the production sorter heads: Wallhaven purity base (wallhaven_sort_merkmale.py) plus
every label of the owner — gold rounds (sort_gold.db) and review decisions from 'imagesort.py sort'
(features.db, table sort_labels, features stored with each label) — owner labels weighted --gewicht.

Writes daten/sort_v<N>_s<k>.npz (next free N) and points daten/sort_kalibrierung.json ("kopf") at it; the
production sorter picks it up on its next run (new cache key -> fresh probabilities). Training variant (with or
without Wallhaven photos) from sort_kalibrierung.json ("variante"), default mit_fotos.

    python sort_train.py [--gewicht 20]
"""
import argparse
import glob
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from pfade import PROJEKT                         # noqa: E402
from sort_basis import trainiere                 # noqa: E402
from sort_pilot import KL                        # noqa: E402
from train2 import Skalierer                     # noqa: E402

KALIB = os.path.join(DATEN, "sort_kalibrierung.json")


def eigene_labels():
    """{pfad: (klasse, merkmale float16)} aus Gold-Runden und sort_labels (sort_labels hat Vorrang)."""
    out = {}
    g = np.load(os.path.join(DATEN, "sort_gold_merkmale.npz"))
    for p, l, x in zip(g["pfade"], g["labels"], g["X"]):
        out[str(p)] = (str(l), x)
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    zo = os.path.join(DATEN, "ordner_sorted.npz")
    if os.path.exists(zo):
        z = np.load(zo)
        Xo = z["X"]                    # einmal laden — jeder z["X"]-Zugriff liest sonst das ganze Array neu
        idx = {str(p): i for i, p in enumerate(z["pfade"])}
        ohne = set(json.load(open(KALIB, encoding="utf-8")).get("runden_ohne", [])) if os.path.exists(KALIB) else set()
        for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'gold%' AND name != 'gold'"):
            if t in ohne:
                continue
            for p, l in db.execute(f"SELECT path, label FROM {t}"):
                if p in idx and p not in out:
                    out[p] = (l, Xo[idx[p]])
    fdb = os.path.join(PROJEKT, "features.db")
    if os.path.exists(fdb):
        c = sqlite3.connect(f"file:{fdb}?mode=ro", uri=True)
        try:
            for p, l, f in c.execute("SELECT path, label, feat FROM sort_labels WHERE feat IS NOT NULL"):
                out[p] = (l, np.frombuffer(f, np.float16))
        except sqlite3.OperationalError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gewicht", type=float, default=20.0)
    a = ap.parse_args()
    kal = json.load(open(KALIB, encoding="utf-8")) if os.path.exists(KALIB) else {}
    variante = kal.get("variante", "mit_fotos")
    wd = os.path.join(DATEN, "wh_sort")
    liste = json.load(open(os.path.join(wd, "liste.json"), encoding="utf-8"))
    X, idx, foto = [], [], []
    for f in sorted(glob.glob(os.path.join(wd, "block_*.npz"))):
        z = np.load(f)
        X.append(z["X"])
        idx.append(z["idx"])
        foto.append(z["foto"])
    X, idx, foto = np.concatenate(X), np.concatenate(idx), np.concatenate(foto)
    y = np.array([KL.index(liste[i][2]) for i in idx])
    split = np.array([liste[i][3] for i in idx])
    maske = foto < 0.5 if variante == "ohne_fotos" else np.ones(len(y), bool)
    tr = np.flatnonzero((split != "val") & maske)
    va = np.flatnonzero((split == "val") & maske)
    eig = eigene_labels()
    ye = np.array([KL.index(l) for l, _ in eig.values()])
    Xe = np.stack([x for _, x in eig.values()]).astype(np.float32)
    print(f"Wallhaven {len(tr)} ({variante}), eigene Labels {len(ye)}: "
          + ", ".join(f"{k} {np.sum(ye == i)}" for i, k in enumerate(KL)), flush=True)
    Xtr = X[tr].astype(np.float32)
    sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
    Xtr = sc.transform(Xtr, inplace=True)
    Xva, Xe = sc.transform(X[va].astype(np.float32)), sc.transform(Xe)
    _, gew = trainiere(np.concatenate([Xtr, Xe]), np.r_[y[tr], ye],
                       np.r_[np.ones(len(tr)), np.full(len(ye), a.gewicht)].astype(np.float32), Xva, y[va], seeds=3)
    n = 1
    while glob.glob(os.path.join(DATEN, f"sort_v{n}_s*.npz")):
        n += 1
    tag = f"sort_v{n}"
    for k, gw in enumerate(gew):
        np.savez(os.path.join(DATEN, f"{tag}_s{k}.npz"), mean=sc.mean_, scale=sc.scale_,
                 w1=gw["0.weight"].astype(np.float16), b1=gw["0.bias"], w2=gw["3.weight"].astype(np.float16),
                 b2=gw["3.bias"], klassen=np.array(KL), rueckgrat="siglip_mid", n_eigen=len(ye))
    kal["kopf"] = tag
    kal["variante"] = variante
    json.dump(kal, open(KALIB, "w", encoding="utf-8"), indent=1)
    print(f"FERTIG {tag} ({len(ye)} eigene Labels) -> {KALIB}")


if __name__ == "__main__":
    main()

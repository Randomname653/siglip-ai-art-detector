r"""sort_aktiv.py — pick the next images for the owner to label (active learning): where the current model is least
sure. Model: SigLIP-2 + MLP on Wallhaven purity plus all gold labels so far (weight 20). Pool: a folder whose
SigLIP features exist (ordner_merkmale.py). 75 % by uncertainty (entropy), 25 % spread over the predicted classes;
pixel duplicates (among the picks and against everything labelled before) removed. -> daten/sort_runde<k>.txt

    python sort_aktiv.py --name sorted --n 400 --runde 2
"""
import argparse
import collections
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_kategorien import daumen                 # noqa: E402
from lesen import DATEN                          # noqa: E402
from sort_gold_eval import trainiere             # noqa: E402
from sort_pilot import KL, labels                # noqa: E402
import train3                                    # noqa: E402
from train2 import Skalierer                     # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sorted")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--runde", type=int, default=2)
    ap.add_argument("--gewicht", type=float, default=20.0)
    ap.add_argument("--kopf", default="", help="fertigen Sortier-Kopf nutzen (z. B. sort_kopf_ohne_fotos) statt neu zu trainieren")
    a = ap.parse_args()
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    tabellen = [t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'gold%'")]
    gelabelt = {p: l for t in tabellen for p, l in db.execute(f"SELECT path, label FROM {t}")}
    print(f"bisher gelabelt: {len(gelabelt)} ({', '.join(tabellen)})")
    # Merkmale der bisher gelabelten Bilder: Runde 1 aus sort_gold_merkmale.npz, spaetere aus dem Ordner-Cache
    z = np.load(os.path.join(DATEN, f"ordner_{a.name}.npz"))
    Xpool, ppool = z["X"], [str(p) for p in z["pfade"]]
    idx = {p: i for i, p in enumerate(ppool)}
    g = np.load(os.path.join(DATEN, "sort_gold_merkmale.npz"))
    Xl = list(g["X"])                  # einmal laden
    yl = [KL.index(str(l)) for l in g["labels"]]
    schon = set(str(p) for p in g["pfade"])
    for p, l in gelabelt.items():
        if p not in schon and p in idx:
            Xl.append(Xpool[idx[p]])
            yl.append(KL.index(l))
    Xl, yl = np.stack(Xl).astype(np.float32), np.array(yl)
    offen = [i for i, p in enumerate(ppool) if p not in gelabelt]
    if a.kopf:
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from sortierer import Kopf
        P = Kopf(a.kopf).proba(Xpool[offen].astype(np.float32))
    else:
        P = None
    train3.RG = ("siglip_mid",)
    X = {st: train3.lade(st, True)[0][0] for st in ("v2", "p2z")} if P is None else {}
    if P is None:
        P = _trainiert(X, Xl, yl, Xpool, offen, a)
    ent = -(P * np.log(np.clip(P, 1e-9, 1))).sum(1)
    reihenfolge = list(np.argsort(-ent))
    vorh = P.argmax(1)
    return _auswahl(a, ppool, idx, gelabelt, offen, reihenfolge, vorh)


def _trainiert(X, Xl, yl, Xpool, offen, a):
    L = labels()
    tr, va = [r for r in L if r[3] == "train"], [r for r in L if r[3] == "val"]
    Xtr = np.stack([np.asarray(X[st][i], np.float32) for st, i, _, _ in tr])
    Xva = np.stack([np.asarray(X[st][i], np.float32) for st, i, _, _ in va])
    ytr, yva = np.array([r[2] for r in tr]), np.array([r[2] for r in va])
    sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
    Xtr, Xva = sc.transform(Xtr, inplace=True), sc.transform(Xva, inplace=True)
    Xl = sc.transform(Xl)
    modell = trainiere(np.concatenate([Xtr, Xl]), np.r_[ytr, yl],
                       np.r_[np.ones(len(ytr)), np.full(len(yl), a.gewicht)].astype(np.float32), Xva, yva, seeds=2)
    return modell(sc.transform(Xpool[offen].astype(np.float32)))


def _auswahl(a, ppool, idx, gelabelt, offen, reihenfolge, vorh):
    rng = np.random.default_rng(a.runde)
    n_uns = int(a.n * 0.75)
    kandidaten = [offen[j] for j in reihenfolge[: n_uns * 3]]
    for k in range(3):
        m = np.flatnonzero(vorh == k)
        kandidaten += [offen[j] for j in rng.choice(m, min(len(m), a.n), replace=False)]
    # Dubletten raus (untereinander und gegen schon Gelabeltes)
    with ThreadPoolExecutor(12) as ex:
        vg = [v for v in ex.map(daumen, list(gelabelt)) if v is not None]
        vk = list(ex.map(daumen, [ppool[i] for i in kandidaten]))
    gesehen = np.stack(vg) if vg else np.zeros((0, 1024), np.float32)
    ausgewaehlt, ziel_uns, ziel_klasse = [], n_uns, collections.Counter()
    n_klasse = (a.n - n_uns) // 3 + 1
    for pos, i in enumerate(kandidaten):
        v = vk[pos]
        if v is None or (len(gesehen) and (gesehen @ v).max() >= 0.97):
            continue
        unsicher = pos < n_uns * 3
        if unsicher and ziel_uns <= 0:
            continue
        if not unsicher:
            k = int(vorh[offen.index(i)])
            if ziel_klasse[k] >= n_klasse:
                continue
            ziel_klasse[k] += 1
        else:
            ziel_uns -= 1
        ausgewaehlt.append(ppool[i])
        gesehen = np.vstack([gesehen, v[None]])
        if len(ausgewaehlt) >= a.n:
            break
    rng.shuffle(ausgewaehlt)
    ziel = os.path.join(DATEN, f"sort_runde{a.runde}.txt")
    open(ziel, "w", encoding="utf-8").write("\n".join(ausgewaehlt))
    pv = collections.Counter(KL[int(vorh[offen.index(idx[p])])] for p in ausgewaehlt)
    print(f"{len(ausgewaehlt)} Bilder -> {ziel}; Modell-Vorhersage darin: {dict(pv)}")


if __name__ == "__main__":
    main()

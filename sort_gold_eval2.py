r"""sort_gold_eval2.py — sorter after the second (active-learning) label round.

Test set: round 1 (table gold, random per folder, one vote per distinct image). Training: Wallhaven purity plus
  R2     round 2 (table gold2, borderline cases picked by the model), weight --gewicht
  R1+R2  additionally the other round-1 folds (5-fold CV over round 1; reposts stay in one fold)
Candidates: A = SigLIP-2 + MLP, C = logistic regression on WD14 tags (today's features), A+C mean.
Then the strictness curve (nsfw if P(nsfw) >= t2, sketchy if P(sketchy)+P(nsfw) >= t1): best agreement for a
ceiling on "too harmless", compared with the existing sorting.

    python sort_gold_eval2.py [--gewicht 20]
"""
import argparse
import collections
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lesen import DATEN                          # noqa: E402
from sort_gold_eval import mass, trainiere      # noqa: E402
from sort_gold_vergleich import ordner_label     # noqa: E402
from sort_pilot import KL, labels                # noqa: E402
from sort_streng_kurve import streng             # noqa: E402
import train3                                    # noqa: E402
from train2 import Skalierer                     # noqa: E402


def kurve(name, P, y, grenzen=(0.03, 0.022, 0.015, 0.01)):
    punkte = [(np.mean(streng(P, t1, t2) < y), np.mean(streng(P, t1, t2) == y), np.mean(streng(P, t1, t2) > y), t1, t2)
              for t1 in np.geomspace(0.005, 0.8, 40) for t2 in np.geomspace(0.005, 0.8, 40)]
    out = {}
    for g in grenzen:
        ok = [pt for pt in punkte if pt[0] <= g + 1e-9]
        if ok:
            h, u, s, t1, t2 = max(ok, key=lambda pt: pt[1])
            out[str(g)] = {"uebereinstimmung": u, "zu_harmlos": h, "zu_streng": s, "t1": t1, "t2": t2}
            print(f"   {name:<14} zu harmlos <= {g:5.1%}: Übereinstimmung {u:6.1%}   zu streng {s:5.1%}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gewicht", type=float, default=20.0)
    a = ap.parse_args()
    from imgutils.tagging import get_wd14_tags
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    import scipy.sparse as sp
    import imagesort as I
    # ---- Runde 1 (Test) ----
    g = np.load(os.path.join(DATEN, "sort_gold_merkmale.npz"))
    gruppe = json.load(open(os.path.join(DATEN, "sort_gold_gruppen.json"), encoding="utf-8"))
    p1 = [str(p) for p in g["pfade"]]
    y1_post = np.array([KL.index(str(l)) for l in g["labels"]])
    grp = collections.defaultdict(list)
    for i, p in enumerate(p1):
        grp[gruppe[p]].append(i)
    gruppen = list(grp.values())
    rep = [v[0] for v in gruppen]
    y1 = np.array([collections.Counter(y1_post[v]).most_common(1)[0][0] for v in gruppen])
    tags1 = [json.loads(str(t)) for t in g["tags"]]
    # ---- Runde 2 (Training) ----
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    r2 = db.execute("SELECT path, label FROM gold2 ORDER BY path").fetchall()
    z = np.load(os.path.join(DATEN, "ordner_sorted.npz"))
    idx = {str(p): i for i, p in enumerate(z["pfade"])}
    r2 = [(p, l) for p, l in r2 if p in idx]
    X2 = z["X"][[idx[p] for p, _ in r2]].astype(np.float32)
    y2 = np.array([KL.index(l) for _, l in r2])
    tcache = os.path.join(DATEN, "sort_gold2_tags.json")
    t2 = json.load(open(tcache)) if os.path.exists(tcache) else {}
    for p, _ in r2:
        if p not in t2:
            rating, gen, chars = get_wd14_tags(p, model_name=I.MODEL_NAME)
            t2[p] = I.featurize(rating, gen, chars)
    json.dump(t2, open(tcache, "w"))
    tags2 = [t2[p] for p, _ in r2]
    print(f"Test Runde 1: {len(rep)} Bilder ({', '.join(f'{KL[k]} {np.sum(y1 == k)}' for k in range(3))}); "
          f"Training Runde 2: {len(r2)} ({', '.join(f'{KL[k]} {np.sum(y2 == k)}' for k in range(3))})\n")
    erg = {}
    alt = [ordner_label(p1[i]) for i in rep]
    m = np.array([o is not None for o in alt])
    erg["alt"] = mass("alt: bisherige Sortierung", y1[m], [KL.index(o) for o in np.array(alt)[m]])
    # ---- Wallhaven-Basis ----
    train3.RG = ("siglip_mid",)
    Xw = {st: train3.lade(st, True)[0][0] for st in ("v2", "p2z")}
    L = labels()
    tr, va = [r for r in L if r[3] == "train"], [r for r in L if r[3] == "val"]
    Xtr = np.stack([np.asarray(Xw[st][i], np.float32) for st, i, _, _ in tr])
    Xva = np.stack([np.asarray(Xw[st][i], np.float32) for st, i, _, _ in va])
    ytr, yva = np.array([r[2] for r in tr]), np.array([r[2] for r in va])
    sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
    Xtr, Xva = sc.transform(Xtr, inplace=True), sc.transform(Xva, inplace=True)
    X1 = sc.transform(g["X"].astype(np.float32))
    X2 = sc.transform(X2)
    tags = json.load(open(os.path.join(DATEN, "sort_pilot_tags.json")))
    tr_c = [r for r in L if r[3] == "train" and f"{r[0]}:{r[1]}" in tags]
    vec = DictVectorizer(sparse=True)
    Xc_wh = vec.fit_transform([tags[f"{r[0]}:{r[1]}"] for r in tr_c])
    yc_wh = np.array([r[2] for r in tr_c])
    Xc1, Xc2 = vec.transform(tags1), vec.transform(tags2)

    def lr_fit(Xs, ys, ws):
        return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(
            sp.vstack([Xc_wh] + Xs), np.concatenate([yc_wh] + ys),
            sample_weight=np.concatenate([np.ones(len(yc_wh))] + ws))
    w = a.gewicht
    # ---- nur Runde 2 im Training ----
    mA = trainiere(np.concatenate([Xtr, X2]), np.r_[ytr, y2], np.r_[np.ones(len(ytr)), np.full(len(y2), w)].astype(np.float32),
                   Xva, yva, seeds=3)
    pA2 = mA(X1[rep])
    pC2 = lr_fit([Xc2], [y2], [np.full(len(y2), w)]).predict_proba(Xc1[rep])
    erg["A_R2"] = mass("A  SigLIP + Runde 2", y1, pA2.argmax(1))
    erg["C_R2"] = mass("C  WD-Tags + Runde 2", y1, pC2.argmax(1))
    erg["AC_R2"] = mass("A+C Runde 2", y1, ((pA2 + pC2) / 2).argmax(1))
    # ---- Runde 1 (CV) + Runde 2 ----
    fold = np.random.default_rng(1).permutation(len(rep)) % 5
    pA12, pC12 = np.zeros((len(rep), 3)), np.zeros((len(rep), 3))
    for f in range(5):
        tri = [i for j in np.flatnonzero(fold != f) for i in gruppen[j]]
        te = np.flatnonzero(fold == f)
        mA = trainiere(np.concatenate([Xtr, X2, X1[tri]]), np.r_[ytr, y2, y1_post[tri]],
                       np.r_[np.ones(len(ytr)), np.full(len(y2) + len(tri), w)].astype(np.float32), Xva, yva, seeds=2)
        pA12[te] = mA(X1[[rep[j] for j in te]])
        pC12[te] = lr_fit([Xc2, Xc1[tri]], [y2, y1_post[tri]], [np.full(len(y2), w), np.full(len(tri), w)]
                          ).predict_proba(Xc1[[rep[j] for j in te]])
    erg["A_R12"] = mass("A  SigLIP + Runde 1 (CV) + 2", y1, pA12.argmax(1))
    erg["C_R12"] = mass("C  WD-Tags + Runde 1 (CV) + 2", y1, pC12.argmax(1))
    erg["AC_R12"] = mass("A+C Runde 1 (CV) + 2", y1, ((pA12 + pC12) / 2).argmax(1))
    print(f"\nStrenge-Kurve (bisherige Sortierung: Übereinstimmung {erg['alt']['uebereinstimmung']:.1%}, "
          f"zu harmlos {erg['alt']['zu_harmlos']:.1%})")
    erg["kurve"] = {n: kurve(n, P, y1) for n, P in (("A R2", pA2), ("A+C R2", (pA2 + pC2) / 2),
                                                    ("A R1+R2", pA12), ("A+C R1+R2", (pA12 + pC12) / 2))}
    np.savez(os.path.join(DATEN, "sort_gold_cv2.npz"), y=y1, pA2=pA2, pC2=pC2, pA12=pA12, pC12=pC12)
    json.dump(erg, open(os.path.join(DATEN, "sort_gold_eval2.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

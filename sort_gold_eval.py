r"""sort_gold_eval.py — sorter candidates measured against the owner's gold labels (one vote per distinct image).

  alt   the existing sorting (folder the image lies in; mostly the old automatic sorter)
  B     WD14 rating as a fixed rule
  C     logistic regression on WD14 tags trained on Wallhaven purity (= today's method, base corpus only)
  A     SigLIP-2 features + MLP trained on Wallhaven purity (no owner labels)
  A+    A, plus the owner's gold labels in training (5-fold CV, reposts kept in one fold, weight --gewicht):
        how much personalisation adds; measured only on the held-out fold
Metrics: agreement, "too harmless" (milder than the owner), "too strict", nsfw->sfw.

    python sort_gold_eval.py [--gewicht 20]
"""
import argparse
import collections
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402
from sort_gold_vergleich import ordner_label     # noqa: E402
from sort_pilot import KL, labels                # noqa: E402
import train3                                    # noqa: E402
from train2 import Skalierer                     # noqa: E402


def mass(name, y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    zeile = {"uebereinstimmung": float(np.mean(y == pred)), "zu_harmlos": float(np.mean(pred < y)),
             "zu_streng": float(np.mean(pred > y)), "nsfw_zu_sfw": int(cm[2, 0]), "cm": cm.tolist()}
    print(f"{name:<44} Übereinstimmung {zeile['uebereinstimmung']:6.1%}   zu harmlos {zeile['zu_harmlos']:5.1%}   "
          f"zu streng {zeile['zu_streng']:5.1%}   nsfw->sfw {cm[2, 0]}")
    return zeile


def trainiere(Xtr, ytr, wtr, Xva, yva, seeds=3):
    import torch
    import torch.nn as nn
    cw = np.array([1 / max(1e-9, np.sum(wtr[ytr == k])) for k in range(3)], np.float32)
    w = (wtr * cw[ytr]).astype(np.float32)
    w /= w.mean()
    netze = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 3)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        Xt, yt, wt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64)), torch.from_numpy(w)

        def vor(X, net=net):
            with torch.no_grad():
                return torch.cat([torch.softmax(net(torch.from_numpy(X[s:s + 4096]).cuda().float()), 1).cpu()
                                  for s in range(0, len(X), 4096)]).numpy()
        best = (-1, None)
        for ep in range(25):
            net.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(perm), 1024):
                b = perm[s:s + 1024]
                l = nn.functional.cross_entropy(net(Xt[b].cuda().float()), yt[b].cuda(), reduction="none")
                loss = (l * wt[b].cuda()).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            acc = np.mean(vor(Xva).argmax(1) == yva)
            if acc > best[0]:
                best = (acc, {k: v.clone() for k, v in net.state_dict().items()})
        net.load_state_dict(best[1])
        netze.append(vor)
    return lambda X: np.mean([v(X) for v in netze], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gewicht", type=float, default=20.0)
    a = ap.parse_args()
    g = np.load(os.path.join(DATEN, "sort_gold_merkmale.npz"))
    gruppe = json.load(open(os.path.join(DATEN, "sort_gold_gruppen.json"), encoding="utf-8"))
    pfade = [str(p) for p in g["pfade"]]
    y_post = np.array([KL.index(str(l)) for l in g["labels"]])
    # ein Bild = eine Stimme: Repraesentant je Gruppe, Mehrheitslabel
    grp = collections.defaultdict(list)
    for i, p in enumerate(pfade):
        grp[gruppe[p]].append(i)
    rep = [v[0] for v in grp.values()]
    y = np.array([collections.Counter(y_post[v]).most_common(1)[0][0] for v in grp.values()])
    print(f"{len(rep)} verschiedene Gold-Bilder: " + ", ".join(f"{KL[k]} {np.sum(y == k)}" for k in range(3)) + "\n")
    erg = {}
    alt = [ordner_label(pfade[i]) for i in rep]
    m = np.array([o is not None for o in alt])
    erg["alt"] = mass("alt: bisherige Sortierung (Ordner)", y[m], [KL.index(o) for o in np.array(alt)[m]])
    R = g["ratings"][rep]
    erg["B"] = mass("B: WD-Rating als Regel", y, np.where(R.argmax(1) == 0, 0, np.where(R.argmax(1) == 1, 1, 2)))
    # C: LR auf WD-Tags (Wallhaven)
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    tags = json.load(open(os.path.join(DATEN, "sort_pilot_tags.json")))
    L = labels()
    tr_c = [r for r in L if r[3] == "train" and f"{r[0]}:{r[1]}" in tags]
    vec = DictVectorizer(sparse=True)
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(
        vec.fit_transform([tags[f"{r[0]}:{r[1]}"] for r in tr_c]), [r[2] for r in tr_c])
    gtags = [json.loads(str(t)) for t in g["tags"]]
    erg["C"] = mass(f"C: LR auf WD-Tags, Wallhaven ({len(tr_c)})", y, lr.predict(vec.transform([gtags[i] for i in rep])))
    # A: SigLIP + MLP (Wallhaven)
    train3.RG = ("siglip_mid",)
    X = {st: train3.lade(st, True)[0][0] for st in ("v2", "p2z")}
    tr = [r for r in L if r[3] == "train"]
    va = [r for r in L if r[3] == "val"]
    Xtr = np.stack([np.asarray(X[st][i], np.float32) for st, i, _, _ in tr])
    Xva = np.stack([np.asarray(X[st][i], np.float32) for st, i, _, _ in va])
    ytr, yva = np.array([r[2] for r in tr]), np.array([r[2] for r in va])
    sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
    Xtr, Xva = sc.transform(Xtr, inplace=True), sc.transform(Xva, inplace=True)
    Xg = sc.transform(g["X"].astype(np.float32))
    modell = trainiere(Xtr, ytr, np.ones(len(ytr), np.float32), Xva, yva)
    pa = modell(Xg[rep])
    erg["A"] = mass("A: SigLIP + MLP, Wallhaven", y, pa.argmax(1))
    # A+: Personalisierung, 5-fach, Reposts bleiben in einem Fold
    rng = np.random.default_rng(1)
    fold = rng.permutation(len(rep)) % 5
    pred = np.zeros(len(rep), int)
    for f in range(5):
        tri = [rep[j] for j in np.flatnonzero(fold != f)]
        # alle Posts der Trainings-Gruppen (auch Dubletten) mit ihrem eigenen Label
        tr_idx = [i for j in np.flatnonzero(fold != f) for i in list(grp.values())[j]]
        Xp = np.concatenate([Xtr, Xg[tr_idx]])
        yp = np.r_[ytr, y_post[tr_idx]]
        wp = np.r_[np.ones(len(ytr)), np.full(len(tr_idx), a.gewicht)].astype(np.float32)
        m2 = trainiere(Xp, yp, wp, Xva, yva, seeds=2)
        te = np.flatnonzero(fold == f)
        pred[te] = m2(Xg[[rep[j] for j in te]]).argmax(1)
        del tri
    erg["A+"] = mass(f"A+: A plus deine Labels (5-fach CV, Gewicht {a.gewicht:g})", y, pred)
    # Wahrscheinlichkeiten der CV fuer die Strenge-Kurve (A+ neu mit Probas, C+ = LR auf Tags + Gold)
    pA, pC = np.zeros((len(rep), 3)), np.zeros((len(rep), 3))
    Xc_wh = vec.transform([tags[f"{r[0]}:{r[1]}"] for r in tr_c])
    yc_wh = np.array([r[2] for r in tr_c])
    Xc_g = vec.transform(gtags)
    import scipy.sparse as sp
    for f in range(5):
        tr_idx = [i for j in np.flatnonzero(fold != f) for i in list(grp.values())[j]]
        te = np.flatnonzero(fold == f)
        te_idx = [rep[j] for j in te]
        m2 = trainiere(np.concatenate([Xtr, Xg[tr_idx]]), np.r_[ytr, y_post[tr_idx]],
                       np.r_[np.ones(len(ytr)), np.full(len(tr_idx), a.gewicht)].astype(np.float32), Xva, yva, seeds=2)
        pA[te] = m2(Xg[te_idx])
        lr2 = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(
            sp.vstack([Xc_wh, Xc_g[tr_idx]]), np.r_[yc_wh, y_post[tr_idx]],
            sample_weight=np.r_[np.ones(len(yc_wh)), np.full(len(tr_idx), a.gewicht)])
        pC[te] = lr2.predict_proba(Xc_g[te_idx])
    erg["C+"] = mass(f"C+: WD-Tags plus deine Labels (CV)", y, pC.argmax(1))
    erg["A+C+"] = mass("A+ und C+ gemittelt", y, ((pA + pC) / 2).argmax(1))
    np.savez(os.path.join(DATEN, "sort_gold_cv.npz"), y=y, pA=pA, pC=pC)

    # Strenge-Kurve: nsfw wenn P(nsfw) >= t2, sonst sketchy wenn P(sketchy)+P(nsfw) >= t1, sonst sfw
    def streng(P, t1, t2):
        return np.where(P[:, 2] >= t2, 2, np.where(P[:, 1] + P[:, 2] >= t1, 1, 0))
    print("\nStrenge-Kurve (niedrigere Schwellen = strenger): beste Übereinstimmung bei höchstens X % 'zu harmlos'")
    alt_punkt = erg["alt"]
    for name, P in (("A+", pA), ("C+", pC), ("A+C+", (pA + pC) / 2)):
        punkte = []
        for t1 in np.linspace(0.05, 0.6, 23):
            for t2 in np.linspace(0.1, 0.7, 13):
                pr = streng(P, t1, t2)
                punkte.append((np.mean(pr < y), np.mean(pr == y), np.mean(pr > y), t1, t2))
        for grenze in (0.03, 0.022, 0.015, 0.01):
            ok = [pt for pt in punkte if pt[0] <= grenze]
            if ok:
                h, u, s, t1, t2 = max(ok, key=lambda pt: pt[1])
                print(f"   {name:<5} zu harmlos <= {grenze:.1%}: Übereinstimmung {u:6.1%}  (zu harmlos {h:.1%}, "
                      f"zu streng {s:.1%}; t1={t1:.2f}, t2={t2:.2f})")
                erg.setdefault("kurve", {}).setdefault(name, {})[f"{grenze}"] = {
                    "uebereinstimmung": u, "zu_harmlos": h, "zu_streng": s, "t1": t1, "t2": t2}
    print(f"   zum Vergleich bisherige Sortierung: Übereinstimmung {alt_punkt['uebereinstimmung']:.1%}, "
          f"zu harmlos {alt_punkt['zu_harmlos']:.1%}")
    json.dump(erg, open(os.path.join(DATEN, "sort_gold_eval.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

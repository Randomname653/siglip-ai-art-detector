r"""sort_basis.py — base model for the sfw / sketchy / nsfw sorter on the full Wallhaven archive (wallhaven_sort_merkmale.py),
measured on the owner's gold labels.

Variants: with / without photos (anime_real photo probability >= 0.5 dropped from the training data). For each:
  Wallhaven test split       (community purity)
  gold round 1, base only    (no owner labels)
  gold round 1, + owner      (round 2 in training, round 1 by 5-fold CV; reposts stay in one fold)
and, for the "+ owner" variant, agreement / too harmless with a review share of 0-30 %.
Heads (SigLIP mean/scale + MLP weights) of the full model (all Wallhaven + both rounds) are saved as
daten/sort_kopf_<variante>_s<k>.npz for the production sorter.

    python sort_basis.py [--gewicht 20]
"""
import argparse
import collections
import glob
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from sort_mit_review import ANTEILE, mit_review  # noqa: E402
from sort_gold_eval import mass                  # noqa: E402
from sort_pilot import KL                        # noqa: E402
from train2 import Skalierer                     # noqa: E402


def trainiere(Xtr, ytr, wtr, Xva, yva, seeds=3, epochen=20):
    """MLP 3 Klassen, klassen-balanciert, fruehes Stoppen auf val; gibt Vorhersage-Funktion und Gewichte zurueck."""
    import torch
    import torch.nn as nn
    cw = np.array([1 / max(1e-9, np.sum(wtr[ytr == k])) for k in range(3)], np.float32)
    w = (wtr * cw[ytr]).astype(np.float32)
    w /= w.mean()
    netze, gewichte = [], []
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
        for ep in range(epochen):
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
        gewichte.append({k: v.cpu().numpy() for k, v in best[1].items()})
    return (lambda X: np.mean([v(X) for v in netze], 0)), gewichte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gewicht", type=float, default=20.0)
    ap.add_argument("--suffix", default="", help="Namenszusatz fuer Koepfe und CV-Wahrscheinlichkeiten, z. B. _r3 "
                                               "(neuer Kopf = neuer Cache-Schluessel in der Produktion)")
    ap.add_argument("--varianten", default="mit_fotos,ohne_fotos")
    a = ap.parse_args()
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
    kat = np.array([liste[i][1] for i in idx])
    split = np.array([liste[i][3] for i in idx])
    print(f"{len(y)} Wallhaven-Bilder; Fotos (>=0.5): {np.mean(foto >= 0.5):.1%} "
          f"(anime {np.mean(foto[kat == 'anime'] >= 0.5):.1%}, general {np.mean(foto[kat == 'general'] >= 0.5):.1%})")
    # Gold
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
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    tabellen = [t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'gold%' AND name != 'gold'")]
    r2 = sorted({p: l for t in tabellen for p, l in db.execute(f"SELECT path, label FROM {t}")}.items())   # alle Trainingsrunden
    zo = np.load(os.path.join(DATEN, "ordner_sorted.npz"))
    oidx = {str(p): i for i, p in enumerate(zo["pfade"])}
    r2 = [(p, l) for p, l in r2 if p in oidx]
    X2raw = zo["X"][[oidx[p] for p, _ in r2]].astype(np.float32)
    y2 = np.array([KL.index(l) for _, l in r2])
    erg = {}
    for variante, maske in (("mit_fotos", np.ones(len(y), bool)), ("ohne_fotos", foto < 0.5)):
        if variante not in a.varianten.split(","):
            continue
        print(f"\n===== {variante} =====")
        tr = np.flatnonzero((split == "train") & maske)
        va = np.flatnonzero((split == "val") & maske)
        te = np.flatnonzero(split == "test")
        Xtr = X[tr].astype(np.float32)
        sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
        Xtr = sc.transform(Xtr, inplace=True)
        Xva, Xte = sc.transform(X[va].astype(np.float32)), sc.transform(X[te].astype(np.float32))
        X1, X2 = sc.transform(g["X"].astype(np.float32)), sc.transform(X2raw.copy())
        basis, _ = trainiere(Xtr, y[tr], np.ones(len(tr), np.float32), Xva, y[va])
        e = {"wallhaven_test": mass("Wallhaven-Test (Community-Label)", y[te], basis(Xte).argmax(1)),
             "gold_basis": mass("Gold Runde 1, nur Wallhaven", y1, basis(X1[rep]).argmax(1))}
        # + Besitzer-Labels: Runde 2 immer, Runde 1 per 5-fach-CV
        fold = np.random.default_rng(1).permutation(len(rep)) % 5
        P = np.zeros((len(rep), 3))
        for f in range(5):
            tri = [i for j in np.flatnonzero(fold != f) for i in gruppen[j]]
            tej = np.flatnonzero(fold == f)
            m, _ = trainiere(np.concatenate([Xtr, X2, X1[tri]]), np.r_[y[tr], y2, y1_post[tri]],
                             np.r_[np.ones(len(tr)), np.full(len(y2) + len(tri), a.gewicht)].astype(np.float32),
                             Xva, y[va], seeds=2)
            P[tej] = m(X1[[rep[j] for j in tej]])
        e["gold_plus"] = mass("Gold Runde 1, + deine Labels (CV)", y1, P.argmax(1))
        e["review"] = {}
        print("   Review-Anteil -> Übereinstimmung / zu harmlos: " + "   ".join(
            f"{int(r * 100)} %: {u:.1%} / {h:.1%}" for r in ANTEILE for u, h in [mit_review(P, y1, r)]))
        for r in ANTEILE:
            e["review"][str(r)] = dict(zip(("uebereinstimmung", "zu_harmlos"), mit_review(P, y1, r)))
        np.save(os.path.join(DATEN, f"sort_basis_P_{variante}{a.suffix}.npy"), P)
        # Endmodell fuer die Produktion: alles Wallhaven + beide Runden
        _, gew = trainiere(np.concatenate([Xtr, X2, X1]), np.r_[y[tr], y2, y1_post],
                           np.r_[np.ones(len(tr)), np.full(len(y2) + len(y1_post), a.gewicht)].astype(np.float32),
                           Xva, y[va], seeds=3)
        for k, gw in enumerate(gew):
            np.savez(os.path.join(DATEN, f"sort_kopf_{variante}{a.suffix}_s{k}.npz"), mean=sc.mean_, scale=sc.scale_,
                     w1=gw["0.weight"].astype(np.float16), b1=gw["0.bias"], w2=gw["3.weight"].astype(np.float16),
                     b2=gw["3.bias"], klassen=np.array(KL), rueckgrat="siglip_mid")
        erg[variante] = e
    json.dump(erg, open(os.path.join(DATEN, "sort_basis.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

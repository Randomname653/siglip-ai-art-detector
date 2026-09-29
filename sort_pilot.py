r"""sort_pilot.py — pilot for the sfw / sketchy / nsfw sorter: which features predict the rating best?

Labels: Wallhaven community purity (sfw / sketchy / nsfw) of the wallpapers already embedded in packs v2
(anime, purity from the source folder) and p2z (wallhaven_general, purity in the manifest). Pack splits.
Compared:
  A  SigLIP-2 features (siglip_mid, as the AI detector) + small MLP, 3 classes, class-balanced
  B  WD14 rating as a fixed rule (general -> sfw, sensitive -> sketchy, questionable/explicit -> nsfw)
  C  the current imagesort sorter: logistic regression on WD14 tag probabilities (DictVectorizer, balanced)
Reported: accuracy, macro F1, confusion (row = true class), and the costly direction "too harmless"
(image put into a milder class than its label), overall and nsfw -> sfw. Plus coverage/accuracy when only
confident predictions are sorted and the rest goes to review.

    python sort_pilot.py [--n-tags 20000]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402
from pfade import DATASETS                        # noqa: E402
import train3                                    # noqa: E402
from train2 import Skalierer                     # noqa: E402

KL = ("sfw", "sketchy", "nsfw")


def labels():
    """(stamm, index, klasse) fuer alle Wallhaven-Bilder mit Reinheit."""
    mf = {}
    for z in open(f"{DATASETS}/wallhaven_general/manifest.jsonl", encoding="utf-8"):
        e = json.loads(z)
        if e.get("datei"):
            mf[e["datei"]] = e.get("ordner")
    out = []
    for st, q in (("v2", "wallhaven"), ("p2z", "wallhaven_general")):
        p = Pack(st)
        for i in np.flatnonzero(p.ok & (p.quelle == q)):
            s = str(p.m[i].get("src") or "")
            lab = os.path.basename(os.path.dirname(s)) if st == "v2" else mf.get(s)
            if lab in KL:
                out.append((st, int(i), KL.index(lab), str(p.split[i])))
    return out


def bericht(name, y, pred, proba=None):
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, pred):
        cm[a, b] += 1
    acc = np.trace(cm) / cm.sum()
    f1 = np.mean([2 * cm[k, k] / max(1, cm[k].sum() + cm[:, k].sum()) for k in range(3)])
    harmlos = np.mean(pred < y)
    print(f"\n{name}: Genauigkeit {acc:.1%}  Makro-F1 {f1:.3f}  zu harmlos {harmlos:.1%}  "
          f"nsfw->sfw {cm[2, 0] / max(1, cm[2].sum()):.1%}  sketchy->sfw {cm[1, 0] / max(1, cm[1].sum()):.1%}")
    print("   Zeile = echte Klasse, Anteil je Vorhersage (sfw / sketchy / nsfw):")
    for k in range(3):
        print(f"   {KL[k]:<8} " + "  ".join(f"{cm[k, j] / max(1, cm[k].sum()):6.1%}" for j in range(3))
              + f"   (n={cm[k].sum()})")
    erg = {"genauigkeit": acc, "makro_f1": f1, "zu_harmlos": harmlos, "cm": cm.tolist()}
    if proba is not None:
        conf = proba.max(1)
        for thr in (0.65, 0.8, 0.9):
            m = conf >= thr
            print(f"   nur sicher >= {thr}: sortiert {m.mean():.0%}, davon richtig {np.mean(pred[m] == y[m]):.1%}, "
                  f"zu harmlos {np.mean(pred[m] < y[m]):.2%}")
            erg[f"sicher_{thr}"] = {"anteil": float(m.mean()), "richtig": float(np.mean(pred[m] == y[m])),
                                    "zu_harmlos": float(np.mean(pred[m] < y[m]))}
    return erg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tags", type=int, default=20000)
    a = ap.parse_args()
    L = labels()
    print(f"{len(L)} Wallhaven-Bilder mit Reinheit", flush=True)
    erg = {}
    # ---------------- A: SigLIP + MLP ----------------
    train3.RG = ("siglip_mid",)
    X = {}
    for st in ("v2", "p2z"):
        X[(st, True)] = train3.lade(st, True)[0][0]           # gestoert (train/val)
        X[(st, False)] = train3.lade(st, False, "test")[0][0]  # ungestoert (test)

    def matrix(rows, aug):
        return np.stack([np.asarray(X[(st, aug)][i], np.float32) for st, i, _, _ in rows])
    tr = [r for r in L if r[3] == "train"]
    va = [r for r in L if r[3] == "val"]
    te = [r for r in L if r[3] == "test"]
    Xtr, Xva, Xte = matrix(tr, True), matrix(va, True), matrix(te, False)
    ytr, yva, yte = (np.array([r[2] for r in rs]) for rs in (tr, va, te))
    sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
    Xtr, Xva, Xte = (sc.transform(x, inplace=True) for x in (Xtr, Xva, Xte))
    import torch
    import torch.nn as nn
    w = np.array([1 / np.mean(ytr == k) for k in range(3)], np.float32)
    w /= w.mean()
    probs = []
    for seed in range(3):
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(Xtr.shape[1], 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 3)).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(w).cuda())
        Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.int64))

        def vor(Xn):
            with torch.no_grad():
                return torch.cat([torch.softmax(net(torch.from_numpy(Xn[s:s + 4096]).cuda().float()), 1).cpu()
                                  for s in range(0, len(Xn), 4096)]).numpy()
        best = (-1, None)
        for ep in range(30):
            net.train()
            perm = torch.randperm(len(Xt))
            for s in range(0, len(perm), 1024):
                b = perm[s:s + 1024]
                loss = lossf(net(Xt[b].cuda().float()), yt[b].cuda())
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            acc = np.mean(vor(Xva).argmax(1) == yva)
            if acc > best[0]:
                best = (acc, {k: v.clone() for k, v in net.state_dict().items()})
        net.load_state_dict(best[1])
        probs.append(vor(Xte))
    pa = np.mean(probs, 0)
    erg["A_siglip_mlp"] = bericht("A  SigLIP + MLP", yte, pa.argmax(1), pa)
    # ---------------- B: WD-Rating-Regel ----------------
    wd = {st: np.load(os.path.join(DATEN, f"{st}_wd.npz"))["rating"] for st in ("v2", "p2z")}
    rb = np.array([wd[st][i] for st, i, _, _ in te])
    ok = rb >= 0
    pb = np.where(rb == 0, 0, np.where(rb == 1, 1, 2))
    erg["B_wd_regel"] = bericht(f"B  WD-Rating als Regel (n={ok.sum()})", yte[ok], pb[ok])
    # ---------------- C: heutiges Verfahren (LR auf WD-Tags) ----------------
    from imgutils.tagging import get_wd14_tags
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    import imagesort as I
    rng = np.random.default_rng(3)
    tr_c = [tr[i] for i in rng.choice(len(tr), min(a.n_tags, len(tr)), replace=False)]
    cache = os.path.join(DATEN, "sort_pilot_tags.json")
    tags = json.load(open(cache)) if os.path.exists(cache) else {}
    packs = {st: Pack(st) for st in ("v2", "p2z")}
    fehlt = [r for r in tr_c + te if f"{r[0]}:{r[1]}" not in tags]
    t0 = time.time()

    def tagge(r):
        rating, gen, chars = get_wd14_tags(packs[r[0]].bild(r[1]), model_name=I.MODEL_NAME)
        return f"{r[0]}:{r[1]}", I.featurize(rating, gen, chars)
    with ThreadPoolExecutor(4) as ex:
        for n, (k, f) in enumerate(ex.map(tagge, fehlt)):
            tags[k] = f
            if n % 2000 == 0:
                print(f"  WD-Tags {n}/{len(fehlt)}  {n / max(1e-6, time.time() - t0):.0f}/s", flush=True)
    json.dump(tags, open(cache, "w"))
    vec = DictVectorizer(sparse=True)
    Xc = vec.fit_transform([tags[f"{r[0]}:{r[1]}"] for r in tr_c])
    yc = np.array([r[2] for r in tr_c])
    lr = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced").fit(Xc, yc)
    pc = lr.predict_proba(vec.transform([tags[f"{r[0]}:{r[1]}"] for r in te]))
    erg["C_lr_wd_tags"] = bericht(f"C  heutiges Verfahren: LR auf WD-Tags ({len(tr_c)} Trainingsbilder)", yte,
                                  pc.argmax(1), pc)
    json.dump(erg, open(os.path.join(DATEN, "sort_pilot.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

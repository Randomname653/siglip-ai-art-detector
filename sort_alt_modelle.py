r"""sort_alt_modelle.py — the old per-folder sorter models (imagesort *.joblib, logistic regression on WD14 tags,
trained in interactive sessions on the owner's labels) measured on the owner's gold labels.

Test = round 1 (one vote per distinct image), also reported on round 2. For each old model: agreement / too
harmless / too strict at its own argmax, the share it would sort automatically (confidence >= 0.65, as in the old
auto mode) and the strictness curve. Then each old model averaged with the new SigLIP model (A, Wallhaven + both
rounds; for round 1 the CV probabilities of sort_gold_eval2.py). Caveat: the old models may have seen some of these
images during their own training sessions (their labels were never stored), which would flatter them.

    python sort_alt_modelle.py
"""
import collections
import glob
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lesen import DATEN                          # noqa: E402
from sort_gold_eval import mass                  # noqa: E402
from sort_gold_eval2 import kurve                # noqa: E402
from sort_pilot import KL                        # noqa: E402


def probas(model, feats):
    klassen, P, _ = model.predict_proba_all(feats)
    out = np.zeros((len(feats), 3))
    for j, k in enumerate(klassen):
        out[:, KL.index(k)] = P[:, j]
    return out


def main():
    import imagesort as I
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
    f1 = [json.loads(str(g["tags"][i])) for i in rep]
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    r2 = db.execute("SELECT path, label FROM gold2 ORDER BY path").fetchall()
    t2 = json.load(open(os.path.join(DATEN, "sort_gold2_tags.json")))
    r2 = [(p, l) for p, l in r2 if p in t2]
    f2, y2 = [t2[p] for p, _ in r2], np.array([KL.index(l) for _, l in r2])
    cv = np.load(os.path.join(DATEN, "sort_gold_cv2.npz"))
    pA = cv["pA12"]
    erg = {}
    print(f"Runde 1: {len(rep)} Bilder, Runde 2: {len(r2)} Bilder\n")
    for f in sorted(glob.glob(os.path.join(os.path.dirname(I.__file__), "*.joblib"))):
        name = os.path.splitext(os.path.basename(f))[0]
        try:
            m = I.Model.load(f)
        except Exception as e:
            print(f"{name}: nicht ladbar ({e})")
            continue
        P1, P2 = probas(m, f1), probas(m, f2)
        n = m.stats.get("n_user_labels")
        print(f"--- {name} ({n} User-Labels, {len(m.vectorizer.vocabulary_)} Merkmale)")
        e = {"R1": mass("   Runde 1", y1, P1.argmax(1)), "R2": mass("   Runde 2 (Grenzfaelle)", y2, P2.argmax(1))}
        auto = P1.max(1) >= 0.65
        e["auto_anteil"] = float(auto.mean())
        e["auto_richtig"] = float(np.mean(P1.argmax(1)[auto] == y1[auto]))
        print(f"   im alten Auto-Modus (conf >= 0.65): {auto.mean():.0%} automatisch, davon richtig "
              f"{e['auto_richtig']:.1%}, zu harmlos {np.mean(P1.argmax(1)[auto] < y1[auto]):.1%}")
        e["kurve"] = kurve(name, P1, y1)
        e["mit_A"] = mass("   gemittelt mit neuem SigLIP-Modell", y1, ((P1 + pA) / 2).argmax(1))
        e["kurve_mit_A"] = kurve(name + "+A", (P1 + pA) / 2, y1)
        erg[name] = e
        print()
    json.dump(erg, open(os.path.join(DATEN, "sort_alt_modelle.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

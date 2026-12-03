r"""sort_nachschaerfen.py — retrain the production sorter with all new review labels and adopt it ONLY if it is better
on the owner's gold labels (User 21.10.: "alle ~200 Klicks nachschaerfen, nur uebernehmen, wenn besser").

Fair test, same as sort_basis.py: gold round 1 by 5-fold CV (reposts stay in one fold, same seed), i.e. the candidate
never sees the gold images it is scored on. Training data = Wallhaven base (variante from sort_kalibrierung.json) +
the other gold rounds (minus "runden_ohne") + every review label from features.db/sort_labels, owner labels weighted
--gewicht. Scored with the CURRENT decision rule (t1/t2/review_conf) against the active model's CV probabilities
(daten/sort_aktiv_P.npy; at first sort_basis_P_<variante>.npy).

Adopted only if: agreement >= active, "too harmless" <= active + 0.5 points, review share <= active + 2 points,
and it actually adds new labels. Then the final heads (all data) -> daten/sort_v<N>_s*.npz, sort_kalibrierung.json
("kopf", "gemessen", "nachgeschaerft") and sort_aktiv_P.npy. The last stdout line is machine-readable:
"ERGEBNIS uebernommen <tag> ..." or "ERGEBNIS verworfen <reason>". Log: daten/sort_nachschaerfen.log

    python sort_nachschaerfen.py [--gewicht 20] [--min-neu 200] [--trocken]
"""
import argparse
import collections
import glob
import json
import os
import sqlite3
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from pfade import PROJEKT                         # noqa: E402
from sort_basis import trainiere                 # noqa: E402
from sort_kalibrieren import auswerten           # noqa: E402
from sort_pilot import KL                        # noqa: E402
from train2 import Skalierer                     # noqa: E402

KALIB = os.path.join(DATEN, "sort_kalibrierung.json")
AKTIV_P = os.path.join(DATEN, "sort_aktiv_P.npy")
LOG = os.path.join(DATEN, "sort_nachschaerfen.log")


def log(text):
    print(text, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {text}\n")


def review_labels(ausser):
    """{pfad: (klasse, merkmale)} aus features.db/sort_labels, ohne die Gold-Runde-1-Bilder (sonst Leck)."""
    out = {}
    fdb = os.path.join(PROJEKT, "features.db")
    if not os.path.exists(fdb):
        return out
    c = sqlite3.connect(f"file:{fdb}?mode=ro", uri=True, timeout=60)
    try:
        for p, l, f in c.execute("SELECT path, label, feat FROM sort_labels WHERE feat IS NOT NULL"):
            if os.path.normcase(p) not in ausser and l in KL:
                out[p] = (l, np.frombuffer(f, np.float16))
    except sqlite3.OperationalError:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gewicht", type=float, default=20.0)
    ap.add_argument("--min-neu", type=int, default=200, help="so viele neue Review-Labels seit dem letzten Mal noetig")
    ap.add_argument("--trocken", action="store_true", help="nur messen, nichts uebernehmen")
    a = ap.parse_args()
    kal = json.load(open(KALIB, encoding="utf-8"))
    variante = kal.get("variante", "mit_fotos")
    t1, t2, conf = kal["t1"], kal["t2"], kal["review_conf"]

    # --- Gold Runde 1 (Pruefsatz) wie in sort_basis.py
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
    assert np.array_equal(y1, np.load(os.path.join(DATEN, "sort_gold_cv2.npz"))["y"]), "Gold-Reihenfolge weicht ab"
    gold1 = {os.path.normcase(p) for p in p1}

    # --- weitere Besitzer-Labels: andere Gold-Runden + Review
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    ohne = set(kal.get("runden_ohne", []))
    tabellen = [t for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'gold%' "
                                         "AND name != 'gold'") if t not in ohne]
    r2 = sorted({p: l for t in tabellen for p, l in db.execute(f"SELECT path, label FROM {t}")}.items())
    zo = np.load(os.path.join(DATEN, "ordner_sorted.npz"))
    oidx = {str(p): i for i, p in enumerate(zo["pfade"])}
    r2 = [(p, l) for p, l in r2 if p in oidx]
    Xo = zo["X"]
    X2raw = Xo[[oidx[p] for p, _ in r2]].astype(np.float32) if r2 else np.zeros((0, Xo.shape[1]), np.float32)
    y2 = np.array([KL.index(l) for _, l in r2], int)
    rv = review_labels(gold1)
    stand = kal.get("nachgeschaerft", {})
    neu = len(rv) - int(stand.get("review_labels", 0))
    log(f"Kandidat: {len(rv)} Review-Labels ({neu:+d} seit dem letzten Mal), {len(r2)} weitere Gold-Labels, "
        f"Regel t1 {t1} / t2 {t2} / conf {conf}, Variante {variante}")
    if neu < a.min_neu:
        log(f"ERGEBNIS verworfen: erst {neu} neue Review-Labels (noetig {a.min_neu})")
        return
    Xr = np.stack([x for _, x in rv.values()]).astype(np.float32) if rv else np.zeros((0, Xo.shape[1]), np.float32)
    yr = np.array([KL.index(l) for l, _ in rv.values()], int)

    # --- Wallhaven-Basis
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
    tr = np.flatnonzero((split == "train") & maske)
    va = np.flatnonzero((split == "val") & maske)
    Xtr = X[tr].astype(np.float32)
    sc = Skalierer().fit(Xtr, np.arange(len(Xtr)))
    Xtr = sc.transform(Xtr, inplace=True)
    Xva = sc.transform(X[va].astype(np.float32))
    X1 = sc.transform(g["X"].astype(np.float32))
    Xb = sc.transform(np.concatenate([X2raw, Xr]))           # Besitzer-Labels ausser Gold 1
    yb = np.r_[y2, yr]
    del X

    # --- 5-fach-CV auf Gold Runde 1 (gleiche Folds wie sort_basis.py)
    fold = np.random.default_rng(1).permutation(len(rep)) % 5
    P = np.zeros((len(rep), 3))
    for f in range(5):
        tri = [i for j in np.flatnonzero(fold != f) for i in gruppen[j]]
        tej = np.flatnonzero(fold == f)
        m, _ = trainiere(np.concatenate([Xtr, Xb, X1[tri]]), np.r_[y[tr], yb, y1_post[tri]],
                         np.r_[np.ones(len(tr)), np.full(len(yb) + len(tri), a.gewicht)].astype(np.float32),
                         Xva, y[va], seeds=2)
        P[tej] = m(X1[[rep[j] for j in tej]])
        print(f"  Fold {f + 1}/5 fertig", flush=True)
    akt_p = AKTIV_P if os.path.exists(AKTIV_P) else os.path.join(DATEN, f"sort_basis_P_{variante}.npy")
    Pa = np.load(akt_p)
    ka = auswerten(Pa, y1, t1, t2, conf)
    kn = auswerten(P, y1, t1, t2, conf)
    zeile = lambda n, w: (f"{n}: Uebereinstimmung {w[0]:.1%}, zu harmlos {w[1]:.1%}, zu streng {w[2]:.1%}, "
                          f"Review {w[3]:.1%}")
    log(zeile("aktiv   ", ka))
    log(zeile("Kandidat", kn))
    gruende = []
    if kn[0] < ka[0]:
        gruende.append("Uebereinstimmung schlechter")
    if kn[1] > ka[1] + 0.005:
        gruende.append("zu harmlos gestiegen")
    if kn[3] > ka[3] + 0.02:
        gruende.append("mehr Review")
    if gruende:
        log("ERGEBNIS verworfen: " + ", ".join(gruende))
        return
    if a.trocken:
        log("ERGEBNIS verworfen: --trocken (waere uebernommen worden)")
        return

    # --- Endmodell aus allem und uebernehmen
    _, gew = trainiere(np.concatenate([Xtr, Xb, X1]), np.r_[y[tr], yb, y1_post],
                       np.r_[np.ones(len(tr)), np.full(len(yb) + len(y1_post), a.gewicht)].astype(np.float32),
                       Xva, y[va], seeds=3)
    n = 1
    while glob.glob(os.path.join(DATEN, f"sort_v{n}_s*.npz")):
        n += 1
    tag = f"sort_v{n}"
    for k, gw in enumerate(gew):
        np.savez(os.path.join(DATEN, f"{tag}_s{k}.npz"), mean=sc.mean_, scale=sc.scale_,
                 w1=gw["0.weight"].astype(np.float16), b1=gw["0.bias"], w2=gw["3.weight"].astype(np.float16),
                 b2=gw["3.bias"], klassen=np.array(KL), rueckgrat="siglip_mid", n_eigen=len(yb) + len(y1_post))
    np.save(AKTIV_P, P)
    kal["kopf_vorher"] = kal.get("kopf")
    kal["kopf"] = tag
    kal["gemessen"] = dict(kal.get("gemessen", {}), uebereinstimmung=kn[0], zu_harmlos=kn[1], zu_streng=kn[2],
                           review_anteil=kn[3], gold_bilder=int(len(y1)))
    kal["nachgeschaerft"] = {"zeit": time.strftime("%Y-%m-%d %H:%M"), "review_labels": len(rv), "kopf": tag}
    tmp = KALIB + ".neu"
    json.dump(kal, open(tmp, "w", encoding="utf-8"), indent=1)
    os.replace(tmp, KALIB)
    log(f"ERGEBNIS uebernommen {tag}: {kn[0]:.1%} statt {ka[0]:.1%} (zu harmlos {kn[1]:.1%}, Review {kn[3]:.1%})")


if __name__ == "__main__":
    main()

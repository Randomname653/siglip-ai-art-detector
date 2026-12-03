r"""band_kopf.py — (16.11.2026) Band-Kopf auf nativen Ausschnitten + Auswahl fuer die "Mensch-Suche".

Kopf: je Rueckgrat (DINOv2-L Schicht 16, DINOv3-L Schicht 20; CLS + Patch-Mittel ueber 8 native Ausschnitte)
eine logistische Probe (C=0.01, Klassen ausgeglichen), trainiert NUR auf Danbooru-Belegen im Band
(bandquellen/manifest.jsonl, ohne WD-Gesperrte). Score = Mittel der z-normierten Logits (spaete Fusion).
Klicks werden NICHT trainiert (Kanal-Shortcut, siehe Gedaechtnis) — sie sind nur Kontrollmessung.

Bericht: Danbooru-Test-Split (je Kuenstler getrennt), Klicks gesamt und innerhalb gemischter Kanaele.

Mensch-Suche (--liste): aus der unverzerrten Zufallsstichprobe je Kanal (band_merkmale, stichprobe=True), nur
Kanaele mit >= 3 nachgewiesenen Menschen (Klicks oder Belege), ohne den lokal ausgeschlossenen Mensch-Hauptkanal (kanaele_lokal.BAND_OHNE), ohne belegte/entschiedene
Bilder. Je Kanal N Bilder: 50 % niedrigster KI-Score, 25 % um die Entscheidungsgrenze, 25 % Zufall.
Topf wird mitgeschrieben, die Reihenfolge ist gemischt. WD-Schutz auf jeder Auswahl (Treffer fliegen raus).

    python band_kopf.py                 Kopf trainieren + Bericht
    python band_kopf.py --liste [--n 8] zusaetzlich die Review-Liste <DATASETS>/mensch_suche/liste.json
"""
import argparse
import collections
import json
import os
import random
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_merkmale import laden                  # noqa: E402
from bandquellen import ZIEL                     # noqa: E402
from pfade import DATASETS                       # noqa: E402
try:                                             # echte Kanalnamen nur lokal (nicht im Repository)
    from kanaele_lokal import BAND_OHNE           # noqa: E402
except ImportError:
    BAND_OHNE = ()

BL = ("v2_16", "v3_20")
WD = os.path.join(os.path.dirname(ZIEL), "wd_gesperrt.json")
AUS = f"{DATASETS}/mensch_suche"


def belege():
    gs = set(json.load(open(WD, encoding="utf-8")))
    out, alle = {}, set()
    for z in open(ZIEL, encoding="utf-8"):
        e = json.loads(z)
        if e.get("datei"):
            alle.add(e["datei"].lower())
        if e.get("datei") and not e.get("grund") and e["datei"].lower() not in gs:
            out[e["datei"].lower()] = e
    return out, alle


def klick_merkmale():
    """Klick-Bilder aus p12z (gleiche Ausschnitte/Schichten): (X je Block, y, Kanalgruppe)."""
    from dino3_probe import datei
    from nativ8 import AUS as AUS8, AUS_IDX, BL as BL8, DIM, KLICK, Pack
    p = Pack("p12z")
    F8 = np.load(AUS8, mmap_mode="r")
    z = np.load(AUS_IDX)
    idx, nc = z["idx"], z["ncrop"]
    z3 = np.load(datei("facebook/dinov3-vitl16-pretrain-lvd1689m"))
    sch, d3 = list(z3["schichten"]), int(z3["d"])
    i3 = sch.index(20)
    k = np.flatnonzero(np.isin(p.quelle[idx], KLICK) & (nc > 0) & z3["gut"])
    c2 = np.r_[np.arange(DIM)[BL8["dino16_cls"]], np.arange(DIM)[BL8["dino16_mean"]]]
    X = {"v2_16": np.stack([F8[r, :nc[r]][:, c2].astype(np.float32).mean(0) for r in k]),
         "v3_20": z3["F"][k][:, i3 * 2 * d3:(i3 + 1) * 2 * d3]}
    return X, p.label[idx][k].astype(int), p.grp[idx][k]


class Kopf:
    def __init__(self):
        self.m, self.mu, self.sd = {}, {}, {}

    def fit(self, X, y):
        w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
        for b in BL:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
            m.fit(X[b], y, logisticregression__sample_weight=w)
            s = m.decision_function(X[b])
            self.m[b], self.mu[b], self.sd[b] = m, s.mean(), s.std()
        return self

    def score(self, X):
        return np.mean([(self.m[b].decision_function(X[b]) - self.mu[b]) / self.sd[b] for b in BL], 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--liste", action="store_true")
    ap.add_argument("--n", type=int, default=4, help="Bilder je Kanal (~72 Kanaele -> ~290 Bilder)")
    a = ap.parse_args()
    liste, F, gut = laden()
    B, alle_belegt = belege()
    pf = [e["pfad"].lower() for e in liste]
    tr = [i for i, p in enumerate(pf) if gut[i] and p in B]
    y = np.array([B[pf[i]]["label"] for i in tr])
    sp = np.array([B[pf[i]]["split"] for i in tr])
    X = {b: F[b][tr].astype(np.float32) for b in BL}
    print(f"{len(liste)} Band-Bilder mit Merkmalen; Belege darunter: {int((y == 0).sum())} Mensch / {int((y == 1).sum())} KI")
    # 1) ehrlicher Danbooru-Test (Kuenstler-Split)
    m_tr = sp != "test"
    k1 = Kopf().fit({b: X[b][m_tr] for b in BL}, y[m_tr])
    print(f"  Danbooru-Test-Split (Kuenstler getrennt): AUC {roc_auc_score(y[~m_tr], k1.score({b: X[b][~m_tr] for b in BL})):.3f}"
          f"  ({int((y[~m_tr] == 0).sum())} M / {int((y[~m_tr] == 1).sum())} KI)")
    # 2) Klicks als Kontrolle (Kopf auf ALLEN Belegen)
    kopf = Kopf().fit(X, y)
    Xk, yk, gk = klick_merkmale()
    sk = kopf.score(Xk)
    gem = [c for c in set(gk) if len(set(yk[gk == c])) == 2]
    mg = np.isin(gk, gem)
    print(f"  Klicks: gesamt {roc_auc_score(yk, sk):.3f}, innerhalb gemischter Kanaele {roc_auc_score(yk[mg], sk[mg]):.3f}"
          f"  ({len(gem)} Kanaele)")
    s_all = np.full(len(liste), np.nan)
    ok = np.flatnonzero(gut)
    s_all[ok] = kopf.score({b: F[b][ok].astype(np.float32) for b in BL})
    np.save(f"{DATASETS}/band_merkmale/band_score.npy", s_all)
    if not a.liste:
        return
    # 3) Mensch-Suche
    from tg_labels import kanal_von, schutz_wd
    from lesen import Pack
    p = Pack("p12z")
    mk = collections.Counter(kanal_von(p.m[i]["src"]) for i in range(len(p.m)) if p.m[i].get("quelle") == "tg_klick_mensch")
    mb = collections.Counter(kanal_von(e["datei"]) for e in B.values() if e["label"] == 0)
    ziel = {k for k in set(e["kanal"] for e in liste) if mk.get(k, 0) + mb.get(k, 0) >= 3 and not k.startswith(BAND_OHNE)}
    rng = random.Random(16)
    jk = collections.defaultdict(list)
    for i, e in enumerate(liste):
        if e.get("stichprobe") and gut[i] and e["kanal"] in ziel and pf[i] not in alle_belegt:
            jk[e["kanal"]].append(i)
    wahl = []
    for kname, ii in jk.items():
        ii = sorted(ii, key=lambda i: s_all[i])
        n = min(a.n, len(ii))
        n_lo, n_mid = n // 2, n // 4
        lo = ii[:n_lo]
        rest = [i for i in ii if i not in lo]
        mid = sorted(rest, key=lambda i: abs(s_all[i]))[:n_mid]
        rest = [i for i in rest if i not in mid]
        zuf = rng.sample(rest, min(n - n_lo - n_mid, len(rest)))
        wahl += [(i, "niedrig") for i in lo] + [(i, "mitte") for i in mid] + [(i, "zufall") for i in zuf]
    zeilen = [dict(datei=liste[i]["pfad"], quelle="suche") for i, _ in wahl]
    namen = [z["datei"] for z in zeilen]
    n_sp = schutz_wd(zeilen)
    raus = {d for d, z in zip(namen, zeilen) if z.get("grund")}
    out = [dict(pfad=liste[i]["pfad"], kanal=liste[i]["kanal"], topf=t, band_score=float(s_all[i]),
                p8sx=liste[i]["p8sx"]) for i, t in wahl if liste[i]["pfad"] not in raus]
    rng.shuffle(out)
    os.makedirs(AUS, exist_ok=True)
    import time
    json.dump(out, open(f"{AUS}/liste.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # dauerhaftes Protokoll (Topf je Bild) fuer die spaetere, nach Topf gewichtete Auswertung — nie ueberschreiben
    json.dump(out, open(f"{AUS}/liste_{time.strftime('%Y-%m-%d_%H%M')}.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"\nMensch-Suche: {len(out)} Bilder aus {len(jk)} Kanaelen ({dict(collections.Counter(o['topf'] for o in out))}),"
          f" WD-Schutz entfernt {len(raus)} -> {AUS}/liste.json")


if __name__ == "__main__":
    main()

r"""band_extra_test.py — (01.12.2026) Bringen die Belege ausserhalb des Bands (band_extra.py) dem Band-Kopf etwas?

Basis = Produktion v3 (Danbooru-Belege + Anreicherung im Band). Varianten fuegen Gruppen aus band_extra hinzu.
Messung wie band_pixiv_test: echte Klicks (179), gesamt + innerhalb gemischter Kanaele, dazu Kopf + p8sx und ein
gepaarter Bootstrap der AUC-Differenz zur Basis (Kopf + p8sx).

    python band_extra_test.py
"""
import collections
import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import band_extra                                # noqa: E402
from band_kopf import BL, Kopf, belege           # noqa: E402
from band_merkmale import laden                  # noqa: E402
from band_pixiv_test import band_klicks, n, neue_belege   # noqa: E402
from pfade import PROJEKT                        # noqa: E402

STICHTAG = "2026-12-01 08:34"                    # band_score v3 live: spaetere Klicks folgen dessen Reihenfolge


def klick_zeit():
    import sqlite3
    c = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    z = {n(p): ts for ts, d, p in c.execute("SELECT ts, decision, path FROM review_log ORDER BY id")
         if d in ("ai_confirmed", "kept_as_human")}
    c.close()
    return z

sys.path.insert(0, PROJEKT)


def main():
    import imagesort as I
    liste, F, gut = laden()
    B, _ = belege()
    pf = [e["pfad"].lower() for e in liste]
    kl = band_klicks()
    ki = [kl.get(n(e["pfad"])) for e in liste]
    anr = {e["datei"].lower() for e in neue_belege(liste, I)}
    basis = [i for i, p in enumerate(pf) if gut[i] and (p in B or p in anr) and ki[i] is None]
    y_basis = [B[pf[i]]["label"] if pf[i] in B else 1 for i in basis]
    # neue Belege, die im Band liegen (Merkmale schon da)
    ib = {band_extra.schl(e["datei"]): e for e in json.load(open(f"{band_extra.ORDNER}/im_band.json", encoding="utf-8"))}
    pos = {band_extra.schl(e["pfad"]): i for i, e in enumerate(liste)}
    ib_i = [(pos[p], e) for p, e in ib.items() if p in pos and gut[pos[p]] and ki[pos[p]] is None and pos[p] not in set(basis)]
    LX, FX, gX = band_extra.laden()
    print(f"Basis {len(basis)} ({sum(y_basis)} KI); neu im Band {len(ib_i)}; ausserhalb gerechnet {int(gX.sum())}")
    print("  ausserhalb:", dict(collections.Counter(e["quelle"] for e, g in zip(LX, gX) if g)))

    te = [i for i in range(len(pf)) if gut[i] and ki[i] is not None]
    yt = np.array([ki[i] for i in te])
    kan = np.array([liste[i]["kanal"] for i in te])
    gem = [c for c in set(kan) if len(set(yt[kan == c])) == 2]
    mg = np.isin(kan, gem)
    kz = klick_zeit()
    spaet = np.array([kz.get(n(liste[i]["pfad"]), "") >= STICHTAG for i in te])
    alt_m = ~spaet
    p8 = np.array([liste[i]["p8sx"] for i in te], dtype=np.float64).clip(1e-6, 1 - 1e-6)
    zp = (np.log(p8 / (1 - p8)) - 3.67) / 2.64
    Xt = {b: F[b][te].astype(np.float32) for b in BL}
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(te), len(te)) for _ in range(2000)]
    boot = [b for b in boot if len(set(yt[b])) == 2]

    def auc(s, m=None):
        if m is None:
            return roc_auc_score(yt, s)
        return roc_auc_score(yt[m], s[m])

    def lauf(name, gruppen_in, gruppen_aus):
        idx = [i for i, e in ib_i if e["quelle"] in gruppen_in]
        xi = [j for j, (e, g) in enumerate(zip(LX, gX)) if g and e["quelle"] in gruppen_aus]
        X = {b: np.concatenate([F[b][basis + idx], FX[b][xi]]).astype(np.float32) for b in BL}
        y = np.array(y_basis + [ib[band_extra.schl(liste[i]["pfad"])]["label"] for i in idx] + [LX[j]["label"] for j in xi])
        s = Kopf().fit(X, y).score(Xt)
        return name, s, y

    Q = sorted({e["quelle"] for e in LX} | {e["quelle"] for _, e in ib_i})
    ki_q = [q for q in Q if not q.startswith(("suche_mensch", "pixiv_name_ohne"))]
    m_q = [q for q in Q if q not in ki_q]
    varianten = [
        ("Basis (Produktion v3)", [], []),
        ("+ neue im Band", Q, []),
        ("+ KI unter_band", Q, [q for q in ki_q if q.endswith("unter_band")]),
        ("+ KI Pixiv-Namen", Q, ["pixiv_name_ki"]),
        ("+ KI Quarantaene", Q, [q for q in ki_q if q.endswith("quarantaene")]),
        ("+ KI alle", Q, ki_q),
        ("+ KI alle + Mensch alle", Q, Q),
        ("+ KI alle + Mensch Suche", Q, ki_q + [q for q in m_q if q.startswith("suche")]),
    ]
    if any(q.startswith("lokal") for q in Q):
        varianten.append(("+ KI ohne lokal + Mensch", Q, [q for q in Q if not q.startswith("lokal")]))
    print(f"Test: {len(te)} Klicks ({int((yt == 0).sum())} M / {int((yt == 1).sum())} KI), {len(gem)} gemischte Kanaele")
    print(f"  davon vor Stichtag {int(alt_m.sum())} ({int(yt[alt_m].sum())} KI), danach {int(spaet.sum())} "
          f"({int(yt[spaet].sum())} KI) — Spalten: gesamt / innerhalb Kanal / nur alte Klicks")
    print(f"  {'p8sx':<30} gesamt {auc(zp):.3f}  Kanal {auc(zp, mg):.3f}  alt {auc(zp, alt_m):.3f}")
    ref = None
    for name, gi, ga in varianten:
        _, s, y = lauf(name, gi, ga)
        k = s + zp
        if ref is None:
            ref = k
        d = [roc_auc_score(yt[b], k[b]) - roc_auc_score(yt[b], ref[b]) for b in boot]
        print(f"  {name:<30} n={len(y):5d} ({int(y.sum())} KI)  Kopf {auc(s):.3f}/{auc(s, mg):.3f}/{auc(s, alt_m):.3f}   "
              f"+p8sx {auc(k):.3f}/{auc(k, mg):.3f}/{auc(k, alt_m):.3f}   Diff {np.mean(d):+.3f} "
              f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]", flush=True)


if __name__ == "__main__":
    main()

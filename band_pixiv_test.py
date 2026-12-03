r"""band_pixiv_test.py — (01.12.2026) Bringen die neuen Pixiv-KI-Belege (aiType 2) dem Band-Kopf etwas?

Vergleich zweier Band-Koepfe (band_kopf.Kopf, gleiche Merkmale), beide ohne die geklickten Bilder trainiert:
  alt   nur Danbooru-Belege (bandquellen/manifest.jsonl, ohne WD-Gesperrte)
  neu   + KI-Belege aus der Quellen-Anreicherung (Pixiv aiType 2 u. a.), WD-Schutz auf jedem neuen Bild
Messung: echte Review-Klicks auf Band-Bildern (< 0,5 s Abstand verworfen), gesamt und innerhalb gemischter Kanaele;
dazu die Kombination mit p8sx (wie imagesort.review_rang: z(p8sx-Logit) + z(Band)).

    python band_pixiv_test.py
"""
import collections
import datetime as dt
import json
import os
import sqlite3
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_kopf import BL, Kopf, belege           # noqa: E402
from band_merkmale import laden                  # noqa: E402
from pfade import DATASETS, PROJEKT              # noqa: E402

sys.path.insert(0, PROJEKT)
DB = os.path.join(PROJEKT, "features.db")
NEU = f"{DATASETS}/band_merkmale/ki_belege_anreicherung.json"


def n(p):
    # Klick-Schluessel = Dateiname: "KI bestaetigt" verschiebt nach _ai_quarantine, der Name bleibt (im Band eindeutig)
    return os.path.basename(os.path.normpath(p)).lower()


def band_klicks():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute("SELECT ts, decision, path FROM review_log ORDER BY id").fetchall()
    c.close()
    prev, k = None, {}
    for ts, d, p in rows:
        x = dt.datetime.fromisoformat(ts)
        gap = (x - prev).total_seconds() if prev else 99.0
        prev = x
        if d in ("ai_confirmed", "kept_as_human"):
            k[n(p)] = None if gap < 0.5 else (1 if d == "ai_confirmed" else 0)
        elif d in ("skipped", "kept_ai", "neu_bewerten", "muell"):
            k.pop(n(p), None)
    return {q: v for q, v in k.items() if v is not None}


def neue_belege(liste, I):
    if os.path.exists(NEU):
        return json.load(open(NEU, encoding="utf-8"))
    icache, scache = I.IqdbCache(), I.SourceCache()
    out = []
    try:
        for e in liste:
            tr = I.quelle_aus_cache(e["pfad"], icache, scache)
            if not tr or I.quelle_urteil(tr)[0] != "ki_beleg":
                continue
            gut = [r for r in tr if r.get("similarity", 0) >= I.SAUCENAO_TRUST_SIMILARITY]
            q = ("pixiv" if any(r.get("pixiv_ai") == 2 for r in gut) else
                 next((r["ki_quelle"] for r in gut if r.get("ki_quelle") and r.get("ai_verdict") in ("ai", "mixed")),
                      "danbooru"))
            if q != "danbooru":
                out.append(dict(datei=e["pfad"], quelle=q))
    finally:
        icache.close()
        scache.close()
    from tg_labels import schutz_wd
    n_sp = schutz_wd(out)
    out = [e for e in out if not e.get("grund")]
    print(f"WD-Schutz: {n_sp} gesperrt", flush=True)
    json.dump(out, open(NEU, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def main():
    import imagesort as I
    liste, F, gut = laden()
    B, _ = belege()
    pf = [e["pfad"].lower() for e in liste]
    kl = band_klicks()
    ki = [kl.get(n(e["pfad"])) for e in liste]
    neu = {e["datei"].lower(): e["quelle"] for e in neue_belege(liste, I)}
    print(f"Neue KI-Belege (ohne Danbooru): {len(neu)} {dict(collections.Counter(neu.values()))}")
    tr_alt = [i for i, p in enumerate(pf) if gut[i] and p in B and ki[i] is None]
    tr_neu = tr_alt + [i for i, p in enumerate(pf) if gut[i] and p in neu and p not in B and ki[i] is None]
    te = [i for i in range(len(pf)) if gut[i] and ki[i] is not None]
    yt = np.array([ki[i] for i in te])
    kan = np.array([liste[i]["kanal"] for i in te])
    gem = [c for c in set(kan) if len(set(yt[kan == c])) == 2]
    mg = np.isin(kan, gem)
    print(f"Test: {len(te)} Klicks auf Band-Bildern ({int((yt == 0).sum())} Mensch / {int((yt == 1).sum())} KI), "
          f"{len(gem)} gemischte Kanaele ({int(mg.sum())} Bilder)")
    p8 = np.array([liste[i]["p8sx"] for i in te], dtype=np.float64).clip(1e-6, 1 - 1e-6)
    lp = np.log(p8 / (1 - p8))
    zp = (lp - 3.67) / 2.64

    def zeile(name, s):
        a = roc_auc_score(yt, s)
        b = roc_auc_score(yt[mg], s[mg]) if mg.sum() and len(set(yt[mg])) == 2 else float("nan")
        print(f"  {name:<26} gesamt {a:.3f}   innerhalb Kanal {b:.3f}")

    zeile("p8sx", zp)
    Xt = {b: F[b][te].astype(np.float32) for b in BL}
    for name, tr in (("alt (Danbooru)", tr_alt), ("neu (+Anreicherung)", tr_neu)):
        y = np.array([B[pf[i]]["label"] if pf[i] in B else 1 for i in tr])
        k = Kopf().fit({b: F[b][tr].astype(np.float32) for b in BL}, y)
        s = k.score(Xt)
        print(f"{name}: Training {int((y == 0).sum())} M / {int((y == 1).sum())} KI")
        zeile("Band-Kopf", s)
        zeile("Band-Kopf + p8sx", s + zp)


if __name__ == "__main__":
    main()

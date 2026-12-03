r"""pixel_test.py — Diagnose D2 (15.11.2026): Gibt es Pixelspuren, die Band-Menschen von Band-KI trennen?

repost_test.py zeigte: p8sx (sieht immer 512 px, semantisch) trennt im Band auch auf den Danbooru-ORIGINALEN nicht
(AUC 0,53). Offen ist, ob Low-Level-Spuren in Originalaufloesung etwas tragen — und ob sie Telegram ueberleben.

Merkmale je Bild (Luminanz, KEIN Herunterskalieren, bis zu 3 Ausschnitte 512x512 gemittelt):
  - Rauschrest r = Y - Median3(Y): Varianz, Kurtosis, Histogramm
  - NPR-artig: Y - Nearest-Upsample(Downsample2(Y)), mittlere Betraege je 2x2-Phase (Upsampling-Gitter)
  - radiales Leistungsspektrum des Rauschrests (32 Baender, log) + Spitzen bei N/2, N/4, N/8 (Generator-Gitter)
Modell: logistische Regression und Gradient Boosting, GroupKFold je Kuenstler (5 Falten).
Stoerfaktor-Kontrollen: Bildgroesse allein, Dateiformat allein, JPEG-8x8-Blockigkeit allein; Ergebnis auch
getrennt nur-JPEG / nur-PNG. Zweiter Arm: dieselben Merkmale auf den Telegram-Reposts.

    python pixel_test.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from pfade import DATASETS                       # noqa: E402

Image.MAX_IMAGE_PIXELS = None
K = 512


def _radial(P, nb=32):
    h, w = P.shape
    yy, xx = np.indices(P.shape)
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    b = np.clip((r * nb).astype(int), 0, nb - 1)
    s = np.bincount(b.ravel(), P.ravel(), nb) / np.maximum(np.bincount(b.ravel(), None, nb), 1)
    return np.log(s + 1e-8)


def merkmale(pfad):
    from scipy.ndimage import median_filter
    try:
        with Image.open(pfad) as im:
            W, H = im.size
            Y = np.asarray(im.convert("L"), np.float32)
    except Exception:
        return None
    if min(Y.shape) < 256:
        return None
    k = min(K, *Y.shape) // 8 * 8
    h, w = Y.shape
    orte = [((h - k) // 2, (w - k) // 2), (0, 0), (h - k, w - k)]
    fs = []
    for y0, x0 in orte:
        c = Y[y0:y0 + k, x0:x0 + k]
        r = c - median_filter(c, 3)
        rv = r.ravel()
        hist = np.histogram(np.clip(rv, -8, 8), bins=16, range=(-8, 8), density=True)[0]
        kurt = ((rv - rv.mean()) ** 4).mean() / (rv.var() ** 2 + 1e-8)
        d = c[::2, ::2]
        up = np.repeat(np.repeat(d, 2, 0), 2, 1)
        n = np.abs(c - up)
        npr = np.array([n[i::2, j::2].mean() for i in (0, 1) for j in (0, 1)])
        npr = npr / (npr.mean() + 1e-6)
        F = np.abs(np.fft.fftshift(np.fft.fft2(r * np.hanning(k)[:, None] * np.hanning(k)[None, :]))) ** 2
        rad = _radial(F)
        mitte = k // 2
        # Spitzen bei Periode 4/8/16 px (Generator-Upsampling-Gitter) und Nyquist (Periode 2, Index 0 nach fftshift)
        spitzen = [np.log(F[mitte, mitte + k // q] + 1e-8) - np.log(np.median(F[mitte, mitte + k // q - 3:mitte + k // q + 4]) + 1e-8)
                   for q in (4, 8, 16)]
        spitzen.append(np.log(F[mitte, 0] + 1e-8) - np.log(np.median(F[mitte, 1:8]) + 1e-8))
        # JPEG-8x8-Blockigkeit (Stoerfaktor, getrennt gefuehrt)
        dx = np.abs(np.diff(c, axis=1))
        block = dx[:, 7::8].mean() / (dx.mean() + 1e-6)
        fs.append(np.r_[np.log(rv.var() + 1e-6), np.log(kurt), hist, npr, rad, spitzen, block])
    f = np.mean(fs, 0)
    return f, (np.log(W * H), W / H), os.path.splitext(pfad)[1].lower() == ".png"


def auswerten(name, X, y, g, maske=None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if maske is not None:
        X, y, g = X[maske], y[maske], g[maske]
    if len(set(y)) < 2 or min((y == 0).sum(), (y == 1).sum()) < 20:
        return
    out = []
    for mod in (make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
                HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200)):
        p = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            mod.fit(X[tr], y[tr])
            p[te] = mod.predict_proba(X[te])[:, 1]
        out.append(roc_auc_score(y, p))
    print(f"  {name:<44} n={len(y):4d} (M {int((y == 0).sum())}, KI {int((y == 1).sum())})  "
          f"AUC logist. {out[0]:.3f}  GBM {out[1]:.3f}", flush=True)


def main():
    d = json.load(open(os.path.join(DATEN, "repost_test_p8sx.json"), encoding="utf-8"))
    Z = json.load(open(f"{DATASETS}/bandquellen/repost_auswahl.json", encoding="utf-8"))
    artist = {e["datei"]: e["artist"] for e in Z}
    # je Original ein Eintrag (mehrere Reposts teilen ein Original)
    zeilen, gesehen = [], set()
    for rep, orig, sim, lab, art in d["paare"]:
        if orig in gesehen:
            continue
        gesehen.add(orig)
        zeilen.append((rep, orig, lab, artist.get(rep, orig)))
    with ProcessPoolExecutor(12) as ex:
        fo = list(ex.map(merkmale, [z[1] for z in zeilen], chunksize=4))
        fr = list(ex.map(merkmale, [z[0] for z in zeilen], chunksize=4))
    ok = [i for i in range(len(zeilen)) if fo[i] is not None and fr[i] is not None]
    y = np.array([zeilen[i][2] for i in ok])
    g = np.array([zeilen[i][3] for i in ok])
    # flaechige Ausschnitte (Rauschrest 0) ergeben log(0) -> endlich begrenzen
    Xo = np.nan_to_num(np.stack([fo[i][0] for i in ok]), nan=0.0, posinf=30.0, neginf=-30.0)
    Xr = np.nan_to_num(np.stack([fr[i][0] for i in ok]), nan=0.0, posinf=30.0, neginf=-30.0)
    groesse = np.stack([fo[i][1] for i in ok])
    png = np.array([fo[i][2] for i in ok])
    print(f"{len(ok)} Bilder mit Merkmalen (Original + Repost), {len(set(g))} Kuenstler-Gruppen\n")
    print("Stoerfaktor-Kontrollen (Original):")
    auswerten("nur Bildgroesse/Seitenverhaeltnis", groesse, y, g)
    auswerten("nur Dateiformat (PNG ja/nein)", png[:, None].astype(float), y, g)
    auswerten("nur JPEG-Blockigkeit", Xo[:, -1:], y, g)
    print("\nPixelspuren OHNE Blockigkeit:")
    auswerten("Original, alle", Xo[:, :-1], y, g)
    auswerten("Original, nur JPEG-Originale", Xo[:, :-1], y, g, ~png)
    auswerten("Original, nur PNG-Originale", Xo[:, :-1], y, g, png)
    auswerten("Telegram-Repost, alle", Xr[:, :-1], y, g)
    auswerten("Telegram-Repost, Original war JPEG", Xr[:, :-1], y, g, ~png)
    auswerten("Telegram-Repost, Original war PNG", Xr[:, :-1], y, g, png)


if __name__ == "__main__":
    main()

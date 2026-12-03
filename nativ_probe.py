r"""nativ_probe.py — Diagnose D2b (15.11.2026): Trennen eingefrorene Rueckgrate auf NATIVEN Ausschnitten besser?

Bisher sieht jedes Rueckgrat das Bild auf 384/224 px herunterskaliert — bei Telegram-Bildern bis 1280/2560 px
gehen dabei hochfrequente Generatorspuren verloren (Faktor 3 bis 6). Hier: je Bild bis zu 4 Ausschnitte
392x392 OHNE Skalierung, gewaehlt nach hoechster Kantenenergie (Gesicht, Haare, Linien statt flacher
Hintergruende), nicht ueberlappend. SigLIP 2 bekommt die mittleren 384 px, DINOv2-L die vollen 392 (28x28
Patches). Merkmale je Schicht gemittelt ueber Patches und Ausschnitte.

Bewertung (wichtig: nicht nur innerhalb der Danbooru-Blase):
  band   -> band     GroupKFold je Kuenstler
  band   -> klicks   trainiert NUR auf Band-Danbooru, getestet auf den echten Review-Klicks des Users
Vergleich: dieselben Probes auf den 512-px-Einbettungen (emb_*_p12z.npy).

    python nativ_probe.py --rechnen      Merkmale (GPU, ~10 min)
    python nativ_probe.py                Auswertung
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402

Image.MAX_IMAGE_PIXELS = None
K = 392
N_CROPS = 4
SIG_S = (7, 12, 17, 22, 27)
DINO_S = (8, 12, 16, 20, 24)
AUS = os.path.join(DATEN, "nativ_p12z.npz")
BAND = ["bandquellen", "bandquellen_ki"]
KLICK = ["tg_klick_mensch", "tg_klick_ki"]


def auswahl(pack):
    wd = np.load(os.path.join(DATEN, f"{pack.stamm}_wd.npz"))
    ok = pack.ok & ~wd["gesperrt"]
    return np.flatnonzero(ok & np.isin(pack.quelle, BAND + KLICK))


def ausschnitte(pfad):
    """Bis zu N_CROPS nicht ueberlappende K x K-Ausschnitte mit der hoechsten Kantenenergie (uint8 RGB)."""
    try:
        with Image.open(pfad) as im:
            x = np.asarray(im.convert("RGB"))
    except Exception:
        return None
    h, w = x.shape[:2]
    if h < K or w < K:      # kleiner als ein Ausschnitt: auffuellen statt skalieren
        p = np.zeros((max(h, K), max(w, K), 3), np.uint8)
        p[:h, :w] = x
        x, h, w = p, *p.shape[:2]
    y = x.mean(2)
    e = np.abs(np.diff(y, axis=0))[:, :-1] + np.abs(np.diff(y, axis=1))[:-1]
    ii = np.pad(e, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    st = K // 4
    kand = []
    for r in range(0, h - K + 1, st):
        for c in range(0, w - K + 1, st):
            r2, c2 = min(r + K, ii.shape[0] - 1), min(c + K, ii.shape[1] - 1)
            kand.append((ii[r2, c2] - ii[r, c2] - ii[r2, c] + ii[r, c], r, c))
    kand.sort(reverse=True)
    wahl = []
    for s, r, c in kand:
        if all(abs(r - r0) >= K or abs(c - c0) >= K for r0, c0 in wahl):
            wahl.append((r, c))
        if len(wahl) == N_CROPS:
            break
    return np.stack([x[r:r + K, c:c + K] for r, c in wahl])


def rechnen():
    import torch
    from transformers import AutoModel, SiglipVisionModel
    p = Pack("p12z")
    idx = auswahl(p)
    pfade = [p.m[i]["src"] for i in idx]
    print(f"{len(idx)} Bilder", flush=True)
    sig = SiglipVisionModel.from_pretrained("google/siglip2-so400m-patch14-384", torch_dtype=torch.float16).cuda().eval()
    dino = AutoModel.from_pretrained("facebook/dinov2-large", torch_dtype=torch.float16).cuda().eval()
    im_m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    FS = np.zeros((len(idx), 5 * 1152), np.float32)
    FD = np.zeros((len(idx), 5 * 2048), np.float32)     # je Schicht CLS + Patch-Mittel
    gut = np.zeros(len(idx), bool)
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for a in range(0, len(idx), 16):
            teile = list(ex.map(ausschnitte, pfade[a:a + 16]))
            for j, c in enumerate(teile):
                if c is None:
                    continue
                t = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).half() / 255.0
                o = (K - 384) // 2
                hs = sig(pixel_values=(t[:, :, o:o + 384, o:o + 384] - 0.5) / 0.5, output_hidden_states=True).hidden_states
                FS[a + j] = torch.cat([hs[s].float().mean(1).mean(0) for s in SIG_S]).cpu().numpy()
                hd = dino(pixel_values=(t - im_m) / im_s, output_hidden_states=True).hidden_states
                FD[a + j] = torch.cat([torch.cat([hd[s][:, 0].float().mean(0), hd[s][:, 1:].float().mean((0, 1))])
                                       for s in DINO_S]).cpu().numpy()
                gut[a + j] = True
            if (a // 16) % 50 == 0:
                print(f"  {a + len(teile)}/{len(idx)}", flush=True)
    np.savez(AUS, idx=idx, siglip=FS, dino=FD, gut=gut)
    print("gespeichert", AUS, int(gut.sum()), "ok", flush=True)


def probe_cv(X, y, g, c=0.05):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    s = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced")).fit(X[tr], y[tr])
        s[te] = m.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, s)


def probe_transfer(Xa, ya, Xb, yb, c=0.05):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced")).fit(Xa, ya)
    return roc_auc_score(yb, m.predict_proba(Xb)[:, 1])


def auswerten():
    p = Pack("p12z")
    d = np.load(AUS)
    idx = d["idx"]
    gut = d["gut"].copy()
    alt = {}
    for r in ("siglip_mid", "dino_mid"):
        alt[r] = np.load(os.path.join(DATEN, f"emb_{r}_p12z.npy"), mmap_mode="r")
        gut &= np.load(os.path.join(DATEN, f"emb_{r}_p12z_ok.npy"))[idx]
    idx = idx[gut]
    q, y, g = p.quelle[idx], p.label[idx].astype(int), p.grp[idx]
    b, k = np.isin(q, BAND), np.isin(q, KLICK)
    print(f"Band {int((y[b] == 0).sum())} M / {int((y[b] == 1).sum())} KI, Klicks {int((y[k] == 0).sum())} M / "
          f"{int((y[k] == 1).sum())} KI\n")
    varianten = {
        "SigLIP 512px (bisher)": (np.asarray(alt["siglip_mid"][idx], np.float32), 1152),
        "SigLIP nativ": (d["siglip"][gut], 1152),
        "DINOv2 512px CLS (bisher)": (np.asarray(alt["dino_mid"][idx], np.float32), 1024),
        "DINOv2 nativ CLS+Patch": (d["dino"][gut], 2048),
    }
    print(f"{'Variante':<28} {'Schicht':<8} {'Band CV':>8} {'Band->Klicks':>13}")
    for name, (X, dd) in varianten.items():
        for s in list(range(5)) + ["alle"]:
            Xs = X if s == "alle" else X[:, s * dd:(s + 1) * dd]
            print(f"{name:<28} {str(s):<8} {probe_cv(Xs[b], y[b], g[b]):8.3f} {probe_transfer(Xs[b], y[b], Xs[k], y[k]):13.3f}",
                  flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rechnen", action="store_true")
    a = ap.parse_args()
    if a.rechnen:
        rechnen()
    else:
        auswerten()


if __name__ == "__main__":
    main()

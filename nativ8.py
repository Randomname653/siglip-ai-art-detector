r"""nativ8.py — Ausbau von nativ_probe.py (15.11.2026): 8 Ausschnitte, Pooling je Ausschnitt, MIL ueber Ausschnitte.

Gespeichert wird JE AUSSCHNITT (nicht gemittelt), damit sich Bild-Aggregationen vergleichen lassen:
  SigLIP 2 Schichten 7/12/17   je Mittel, Streuung, Top-25-%-Mittel (Token mit groesster Norm-Abweichung)
  DINOv2-L Schichten 12/16     je CLS, Mittel, Streuung, Top-25-%-Mittel
Ausschnitte: bis zu 8 je 392 px ohne Skalierung, nach Kantenenergie, Ueberlappung hoechstens 50 %.

Auswertung (trainiert NUR auf Band-Danbooru, getestet auf den User-Klicks; dazu Band-CV je Kuenstler):
  Bild-Mittel        Ausschnitts-Merkmale gemittelt, ein Klassifikator je Bild (wie nativ_probe)
  Crop-Klassifikator jeder Ausschnitt mit Bild-Label trainiert; Bildscore = Mittel / Max / Mittel+Max / LogSumExp

    python nativ8.py --rechnen
    python nativ8.py
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402
from nativ_probe import BAND, KLICK, K, auswahl  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
N = 8
SIG_S = (7, 12, 17)
DINO_S = (12, 16)
AUS = os.path.join(DATEN, "nativ8_p12z.npy")
AUS_IDX = os.path.join(DATEN, "nativ8_p12z_idx.npz")
# Spaltenbloecke (Name -> Slice) im gespeicherten Merkmalsvektor
BL = {}
_o = 0
for _s in SIG_S:
    for _a in ("mean", "std", "top"):
        BL[f"sig{_s}_{_a}"] = slice(_o, _o + 1152)
        _o += 1152
for _s in DINO_S:
    for _a in ("cls", "mean", "std", "top"):
        BL[f"dino{_s}_{_a}"] = slice(_o, _o + 1024)
        _o += 1024
DIM = _o


def ausschnitte8(pfad):
    try:
        with Image.open(pfad) as im:
            x = np.asarray(im.convert("RGB"))
    except Exception:
        return None
    return ausschnitte8_arr(x)


def ausschnitte8_arr(x):
    """Wie ausschnitte8, aber auf einem RGB-Array (02.12.: lora_test normiert Paare vorher ins Telegram-Format)."""
    h, w = x.shape[:2]
    if h < K or w < K:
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
        if all(abs(r - r0) >= K // 2 or abs(c - c0) >= K // 2 for r0, c0 in wahl):
            wahl.append((r, c))
        if len(wahl) == N:
            break
    return np.stack([x[r:r + K, c:c + K] for r, c in wahl])


def _pool(t):
    """t: (crops, tokens, dim) -> mean, std, top-25-%-Mittel (Token mit groesster Abweichung vom Mittel)."""
    import torch
    mu = t.mean(1)
    sd = t.std(1)
    dev = (t - mu[:, None]).norm(dim=2)
    k = max(1, t.shape[1] // 4)
    top = torch.gather(t, 1, dev.topk(k, dim=1).indices[..., None].expand(-1, -1, t.shape[2])).mean(1)
    return mu, sd, top


def rechnen():
    import torch
    from transformers import AutoModel, SiglipVisionModel
    p = Pack("p12z")
    idx = auswahl(p)
    pfade = [p.m[i]["src"] for i in idx]
    sig = SiglipVisionModel.from_pretrained("google/siglip2-so400m-patch14-384", dtype=torch.float16).cuda().eval()
    dino = AutoModel.from_pretrained("facebook/dinov2-large", dtype=torch.float16).cuda().eval()
    im_m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    F = np.lib.format.open_memmap(AUS, "w+", np.float16, (len(idx), N, DIM))
    ncrop = np.zeros(len(idx), np.int8)
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for a in range(0, len(idx), 16):
            for j, c in enumerate(ex.map(ausschnitte8, pfade[a:a + 16])):
                if c is None:
                    continue
                t = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).half() / 255.0
                o = (K - 384) // 2
                hs = sig(pixel_values=(t[:, :, o:o + 384, o:o + 384] - 0.5) / 0.5, output_hidden_states=True).hidden_states
                teile = []
                for s in SIG_S:
                    teile += list(_pool(hs[s].float()))
                hd = dino(pixel_values=(t - im_m) / im_s, output_hidden_states=True).hidden_states
                for s in DINO_S:
                    h = hd[s].float()
                    teile += [h[:, 0]] + list(_pool(h[:, 1:]))
                F[a + j, :len(c)] = torch.cat(teile, 1).cpu().numpy().astype(np.float16)
                ncrop[a + j] = len(c)
            if (a // 16) % 50 == 0:
                print(f"  {a + 16}/{len(idx)}", flush=True)
    F.flush()
    np.savez(AUS_IDX, idx=idx, ncrop=ncrop)
    print("gespeichert", int((ncrop > 0).sum()), "Bilder, Ausschnitte im Mittel", round(float(ncrop[ncrop > 0].mean()), 2), flush=True)


def _lr(c=0.01):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced"))


def auswerten():
    from scipy.special import logsumexp
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    p = Pack("p12z")
    F = np.load(AUS, mmap_mode="r")
    z = np.load(AUS_IDX)
    idx, nc = z["idx"], z["ncrop"]
    q, y, g = p.quelle[idx], p.label[idx].astype(int), p.grp[idx]
    b, k = np.flatnonzero(np.isin(q, BAND) & (nc > 0)), np.flatnonzero(np.isin(q, KLICK) & (nc > 0))
    print(f"Ausschnitte je Bild: Mittel {nc[nc > 0].mean():.2f}, Verteilung {np.bincount(nc)[1:].tolist()}\n")

    def spalten(namen):
        return np.r_[tuple(np.arange(DIM)[BL[n]] for n in namen)]

    def bild_mittel(rows, cols):
        X = np.zeros((len(rows), len(cols)), np.float32)
        for i, r in enumerate(rows):
            X[i] = F[r, :nc[r]][:, cols].astype(np.float32).mean(0)
        return X

    def crops(rows, cols):
        Xs, own = [], []
        for i, r in enumerate(rows):
            Xs.append(F[r, :nc[r]][:, cols].astype(np.float32))
            own += [i] * int(nc[r])
        return np.concatenate(Xs), np.array(own)

    def agg(s, own, n):
        out = {}
        lg = np.log(np.clip(s, 1e-6, 1 - 1e-6) / np.clip(1 - s, 1e-6, 1))
        for name in ("mittel", "max", "mittel+max", "lse"):
            v = np.zeros(n)
            for i in range(n):
                w = lg[own == i]
                v[i] = {"mittel": w.mean(), "max": w.max(), "mittel+max": w.mean() + w.max(),
                        "lse": logsumexp(w) - np.log(len(w))}[name]
            out[name] = v
        return out

    varianten = {
        "SigLIP12 mean (wie bisher)": ["sig12_mean"],
        "SigLIP12 mean+std": ["sig12_mean", "sig12_std"],
        "SigLIP12 top25": ["sig12_top"],
        "SigLIP12 mean+std+top": ["sig12_mean", "sig12_std", "sig12_top"],
        "DINO16 cls+mean (wie bisher)": ["dino16_cls", "dino16_mean"],
        "DINO16 cls+mean+std": ["dino16_cls", "dino16_mean", "dino16_std"],
        "DINO16 top25": ["dino16_top"],
        "DINO16 alles": ["dino16_cls", "dino16_mean", "dino16_std", "dino16_top"],
        "SigLIP7-17 mean + DINO12-16 cls+mean": ["sig7_mean", "sig12_mean", "sig17_mean",
                                                 "dino12_cls", "dino12_mean", "dino16_cls", "dino16_mean"],
        "SigLIP7-17 mean+std + DINO12-16 alles": ["sig7_mean", "sig7_std", "sig12_mean", "sig12_std", "sig17_mean",
                                                  "sig17_std"] + [f"dino{s}_{a}" for s in DINO_S for a in ("cls", "mean", "std", "top")],
    }
    print(f"{'Merkmale':<40} {'Aggregation':<12} {'Band CV':>8} {'->Klicks':>9}")
    for name, bl in varianten.items():
        cols = spalten(bl)
        Xb, Xk = bild_mittel(b, cols), bild_mittel(k, cols)
        cv = np.zeros(len(b))
        for tr, te in GroupKFold(5).split(Xb, y[b], g[b]):
            cv[te] = _lr().fit(Xb[tr], y[b][tr]).predict_proba(Xb[te])[:, 1]
        tk = _lr().fit(Xb, y[b]).predict_proba(Xk)[:, 1]
        print(f"{name:<40} {'Bild-Mittel':<12} {roc_auc_score(y[b], cv):8.3f} {roc_auc_score(y[k], tk):9.3f}", flush=True)
    # Crop-Klassifikator + MIL-Aggregation fuer die beiden staerksten Einzelbloecke und die Kombination
    for name in ("SigLIP12 mean+std", "DINO16 cls+mean+std", "SigLIP7-17 mean + DINO12-16 cls+mean"):
        cols = spalten(varianten[name])
        Cb, ob = crops(b, cols)
        Ck, ok_ = crops(k, cols)
        yb_c = y[b][ob]
        cv_s = np.zeros(len(Cb))
        for tr, te in GroupKFold(5).split(Cb, yb_c, g[b][ob]):
            cv_s[te] = _lr().fit(Cb[tr], yb_c[tr]).predict_proba(Cb[te])[:, 1]
        tk_s = _lr().fit(Cb, yb_c).predict_proba(Ck)[:, 1]
        A_cv, A_k = agg(cv_s, ob, len(b)), agg(tk_s, ok_, len(k))
        for a in A_cv:
            print(f"{name:<40} {'Crop/' + a:<12} {roc_auc_score(y[b], A_cv[a]):8.3f} {roc_auc_score(y[k], A_k[a]):9.3f}", flush=True)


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

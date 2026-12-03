r"""dino3_probe.py — (15.11.2026) DINOv3 auf nativen Ausschnitten, gleicher Test wie nativ8/oof_klicks.

Dieselben bis zu 8 Ausschnitte (nativ8.ausschnitte8, 392 px, ohne Skalierung); DINOv3 bekommt die mittleren
384 px (Patch 16 -> 24x24). Token-Reihenfolge: CLS, Register, Patches. Je Schicht CLS + Patch-Mittel, ueber
Ausschnitte gemittelt.

Bewertung: nur Danbooru -> Klicks, sowie Danbooru + Klicks (Gewicht 1) kanal-getrennt Out-of-Fold.

    python dino3_probe.py --rechnen [--modell facebook/dinov3-vitl16-pretrain-lvd1689m]
    python dino3_probe.py [--modell ...]
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402
from nativ8 import AUS as AUS8, AUS_IDX, BL, DIM, K, ausschnitte8   # noqa: E402
from nativ_probe import BAND, KLICK, auswahl     # noqa: E402


def datei(modell):
    return os.path.join(DATEN, f"dino3_{modell.split('/')[-1]}_p12z.npz")


def rechnen(modell):
    import torch
    from transformers import AutoModel
    p = Pack("p12z")
    idx = auswahl(p)
    pfade = [p.m[i]["src"] for i in idx]
    m = AutoModel.from_pretrained(modell, dtype=torch.bfloat16).cuda().eval()   # fp16 laeuft ueber (NaN)
    nreg = int(getattr(m.config, "num_register_tokens", 0))
    nl = int(m.config.num_hidden_layers)
    schichten = sorted({round(nl * f) for f in (1 / 3, 1 / 2, 2 / 3, 5 / 6, 1)})
    d = int(m.config.hidden_size)
    print(f"{modell}: {nl} Bloecke, Register {nreg}, Schichten {schichten}, dim {d}", flush=True)
    im_m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    Fm = np.zeros((len(idx), len(schichten) * 2 * d), np.float32)
    gut = np.zeros(len(idx), bool)
    o = (K - 384) // 2
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for a in range(0, len(idx), 16):
            for j, c in enumerate(ex.map(ausschnitte8, pfade[a:a + 16])):
                if c is None:
                    continue
                t = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).float()[:, :, o:o + 384, o:o + 384] / 255.0
                hs = m(pixel_values=((t - im_m) / im_s).to(torch.bfloat16), output_hidden_states=True).hidden_states
                Fm[a + j] = torch.cat([torch.cat([hs[s][:, 0].float().mean(0), hs[s][:, 1 + nreg:].float().mean((0, 1))])
                                       for s in schichten]).cpu().numpy()
                gut[a + j] = True
            if (a // 16) % 50 == 0:
                print(f"  {a + 16}/{len(idx)}", flush=True)
    np.savez(datei(modell), idx=idx, F=Fm, gut=gut, schichten=np.array(schichten), d=d)
    print("gespeichert", flush=True)


def auswerten(modell):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    p = Pack("p12z")
    z = np.load(datei(modell))
    idx, Fm, gut, sch, d = z["idx"], z["F"], z["gut"], z["schichten"], int(z["d"])
    q, y, g = p.quelle[idx], p.label[idx].astype(int), p.grp[idx]
    b = np.flatnonzero(np.isin(q, BAND) & gut)
    k = np.flatnonzero(np.isin(q, KLICK) & gut)
    yb, yk, gk = y[b], y[k], g[k]
    # DINOv2-16 aus nativ8 als Referenz, gleiche Bilder
    F8 = np.load(AUS8, mmap_mode="r")
    nc = np.load(AUS_IDX)["ncrop"]
    c2 = np.r_[np.arange(DIM)[BL["dino16_cls"]], np.arange(DIM)[BL["dino16_mean"]]]

    def v2(rows):
        return np.stack([F8[r, :nc[r]][:, c2].astype(np.float32).mean(0) for r in rows])

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))

    def gew(yt, quelle_w):
        sw = quelle_w.astype(float).copy()
        for c_ in (0, 1):
            sw[yt == c_] *= len(yt) / (2 * sw[yt == c_].sum() / sw.mean())
        return sw

    def bewerte(Xb, Xk):
        m = lr().fit(Xb, yb, logisticregression__sample_weight=gew(yb, np.ones(len(yb))))
        t = roc_auc_score(yk, m.predict_proba(Xk)[:, 1])
        s = np.zeros(len(yk))
        for tr, te in GroupKFold(5).split(Xk, yk, gk):
            yt = np.r_[yb, yk[tr]]
            m = lr().fit(np.r_[Xb, Xk[tr]], yt, logisticregression__sample_weight=gew(yt, np.ones(len(yt))))
            s[te] = m.predict_proba(Xk[te])[:, 1]
        return t, roc_auc_score(yk, s)

    print(f"Band {len(b)}, Klicks {len(k)} ({int((yk == 0).sum())} M)\n")
    print(f"{'Merkmale':<34} {'Danbooru->Klicks':>17} {'+Klicks OOF':>12}")
    t, o = bewerte(v2(b), v2(k))
    print(f"{'DINOv2-L Schicht 16 (Referenz)':<34} {t:17.3f} {o:12.3f}", flush=True)
    for i, s in enumerate(sch):
        sl = slice(i * 2 * d, (i + 1) * 2 * d)
        t, o = bewerte(Fm[b][:, sl], Fm[k][:, sl])
        print(f"{'DINOv3 Schicht ' + str(s):<34} {t:17.3f} {o:12.3f}", flush=True)
    t, o = bewerte(Fm[b], Fm[k])
    print(f"{'DINOv3 alle Schichten':<34} {t:17.3f} {o:12.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rechnen", action="store_true")
    ap.add_argument("--modell", default="facebook/dinov3-vitl16-pretrain-lvd1689m")
    a = ap.parse_args()
    if a.rechnen:
        rechnen(a.modell)
    else:
        auswerten(a.modell)


if __name__ == "__main__":
    main()

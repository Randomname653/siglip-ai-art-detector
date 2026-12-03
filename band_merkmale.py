r"""band_merkmale.py — (16.11.2026) Native Ausschnitts-Merkmale fuer ALLE offenen Band-Bilder, dauerhaft gecacht.

Band wie in imagesort quellen-vorab: p8sx 0.5..0.9999, nicht in _ai_quarantine, nicht schon im Review
entschieden, ohne Telegram-Aera-Alibi (Post vor 08/2022). Anders als dort auch Bilder MIT Quellen-Ergebnis
(die belegten werden Trainingsdaten, die offenen bekommen einen Band-Score).

Je Bild bis zu 8 native 392er-Ausschnitte (nativ8.ausschnitte8), ueber Ausschnitte gemittelt:
  sig12    SigLIP 2 Schicht 12, Patch-Mittel                    1152
  v2_16    DINOv2-L Schicht 16, CLS + Patch-Mittel              2048
  v3_12    DINOv3-L Schicht 12, CLS + Patch-Mittel (bfloat16)   2048
  v3_20    DINOv3-L Schicht 20, CLS + Patch-Mittel              2048
Ablage: <DATASETS>/band_merkmale/teil_NNNN.npz (je 500 Bilder, fortsetzbar) + pfade.json.

    python band_merkmale.py --liste      nur Band-Liste bauen und zaehlen
    python band_merkmale.py              rechnen (setzt fort)
"""
import argparse
import glob
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nativ8 import K, ausschnitte8               # noqa: E402
from pfade import DATASETS, PROJEKT              # noqa: E402

ORDNER = f"{DATASETS}/band_merkmale"
LISTE = f"{ORDNER}/pfade.json"
TEIL = 500
BLOECKE = {"sig12": 1152, "v2_16": 2048, "v3_12": 2048, "v3_20": 2048}


def band_liste():
    sys.path.insert(0, PROJEKT)
    import imagesort as I
    c = sqlite3.connect(f"file:{I.CACHE_DB_PATH}?mode=ro", uri=True)
    w = f"{PROJEKT}/Kanaele"
    rows = c.execute("SELECT path, score FROM ai_scores WHERE model_name=? AND path >= ? AND path < ? AND score >= ? "
                     "AND score < ?", (I.AI_MODELS_T1[0][0], w, w + "\U0010ffff", I.P8SX_HIGH, I.P8SX_AUTO)).fetchall()
    c.close()
    rl = I.ReviewDecisionLog()
    try:
        entschieden = rl.resolved_keep_paths()
    finally:
        rl.close()
    out = []
    for p, s in rows:
        if "_ai_quarantine" in p or p in entschieden:
            continue
        pd = I.telegram_post_date(p)
        if pd is not None and pd < I.AI_ERA_CUTOFF:
            continue
        if os.path.exists(p):
            out.append({"pfad": p, "p8sx": float(s)})
    out.sort(key=lambda e: e["pfad"].lower())
    return out


def rechnen(liste):
    import torch
    from transformers import AutoModel, SiglipVisionModel
    sig = SiglipVisionModel.from_pretrained("google/siglip2-so400m-patch14-384", dtype=torch.float16).cuda().eval()
    v2 = AutoModel.from_pretrained("facebook/dinov2-large", dtype=torch.float16).cuda().eval()
    v3 = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m", dtype=torch.bfloat16).cuda().eval()
    nreg = int(getattr(v3.config, "num_register_tokens", 0))
    im_m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    o = (K - 384) // 2
    pfade = [e["pfad"] for e in liste]
    for t0 in range(0, len(pfade), TEIL):
        ziel = f"{ORDNER}/teil_{t0 // TEIL:04d}.npz"
        if os.path.exists(ziel):
            continue
        teil = pfade[t0:t0 + TEIL]
        F = {n: np.zeros((len(teil), d), np.float16) for n, d in BLOECKE.items()}
        gut = np.zeros(len(teil), bool)
        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for a in range(0, len(teil), 16):
                for j, c in enumerate(ex.map(ausschnitte8, teil[a:a + 16])):
                    if c is None:
                        continue
                    t = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).float() / 255.0
                    tc = t[:, :, o:o + 384, o:o + 384]
                    hs = sig(pixel_values=((tc - 0.5) / 0.5).half(), output_hidden_states=True).hidden_states
                    F["sig12"][a + j] = hs[12].float().mean((0, 1)).cpu().numpy()
                    hd = v2(pixel_values=((t - im_m) / im_s).half(), output_hidden_states=True).hidden_states[16].float()
                    F["v2_16"][a + j] = torch.cat([hd[:, 0].mean(0), hd[:, 1:].mean((0, 1))]).cpu().numpy()
                    h3 = v3(pixel_values=((tc - im_m) / im_s).to(torch.bfloat16), output_hidden_states=True).hidden_states
                    for s in (12, 20):
                        h = h3[s].float()
                        F[f"v3_{s}"][a + j] = torch.cat([h[:, 0].mean(0), h[:, 1 + nreg:].mean((0, 1))]).cpu().numpy()
                    gut[a + j] = True
        np.savez(ziel + ".tmp.npz", gut=gut, **F)
        os.replace(ziel + ".tmp.npz", ziel)
        print(f"  {min(t0 + TEIL, len(pfade))}/{len(pfade)}", flush=True)
    print("FERTIG", flush=True)


def laden():
    """-> (liste, {block: array}, gut) ueber alle fertigen Teile."""
    liste = json.load(open(LISTE, encoding="utf-8"))
    teile = sorted(glob.glob(f"{ORDNER}/teil_*.npz"))
    zs = [np.load(t) for t in teile]
    n = sum(len(z["gut"]) for z in zs)
    return liste[:n], {b: np.concatenate([z[b] for z in zs]) for b in BLOECKE}, np.concatenate([z["gut"] for z in zs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--liste", action="store_true")
    a = ap.parse_args()
    os.makedirs(ORDNER, exist_ok=True)
    if os.path.exists(LISTE):
        liste = json.load(open(LISTE, encoding="utf-8"))
    else:
        liste = band_liste()
        json.dump(liste, open(LISTE, "w", encoding="utf-8"))
    print(f"{len(liste)} offene Band-Bilder", flush=True)
    if not a.liste:
        rechnen(liste)


if __name__ == "__main__":
    main()

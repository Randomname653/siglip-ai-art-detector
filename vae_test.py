r"""vae_test.py — Diagnose D6 (15.11.2026): Ueberlebt die VAE-Decoder-Spur Telegram? (AEROBLADE-Prinzip, trainingsfrei)

Jedes Latent-Diffusion-Bild ist eine Ausgabe des VAE-Decoders. Solche Bilder liegen nahe an dessen Bildmenge:
kodieren + dekodieren veraendert sie weniger als menschliche Bilder (Ricker et al., AEROBLADE, CVPR 2024).
Illustrious/NoobAI/Pony/Animagine nutzen den SDXL-VAE, NAI v1/SD 1.x den SD-1.5-VAE — beide liegen lokal.

Je Bild dieselben bis zu 4 nativen 392er-Ausschnitte wie nativ_probe.py (keine Skalierung). Fehlermasse:
  mse        mittlerer quadratischer Pixelfehler
  hp         Fehler auf dem Hochpass (Laplace) — dort sitzt die Decoder-Spur
Score = -Fehler (kleiner Fehler = eher KI); min ueber beide VAEs wie bei AEROBLADE.
KEIN Training -> keine Danbooru-Blase: direkt auf Band UND auf den Review-Klicks auswertbar.

    python vae_test.py
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN, Pack                    # noqa: E402
from nativ_probe import BAND, KLICK, auswahl, ausschnitte   # noqa: E402

HUB = os.path.expanduser("~/.cache/huggingface/hub")
VAES = {"sdxl": "models--stabilityai--stable-diffusion-xl-base-1.0",
        "sd15": "models--stable-diffusion-v1-5--stable-diffusion-v1-5"}
AUS = os.path.join(DATEN, "vae_test_p12z.npz")


def vae_pfad(name):
    snap = os.path.join(HUB, VAES[name], "snapshots")
    return os.path.join(snap, os.listdir(snap)[0], "vae")


def main():
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL
    from sklearn.metrics import roc_auc_score
    p = Pack("p12z")
    idx = auswahl(p)
    pfade = [p.m[i]["src"] for i in idx]
    lap = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]], dtype=torch.float32, device="cuda").view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    if not os.path.exists(AUS):
        vaes = {n: AutoencoderKL.from_pretrained(vae_pfad(n), torch_dtype=torch.float32).cuda().eval() for n in VAES}
        E = np.full((len(idx), len(VAES), 2), np.nan, np.float32)
        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for a in range(0, len(idx), 16):
                for j, c in enumerate(ex.map(ausschnitte, pfade[a:a + 16])):
                    if c is None:
                        continue
                    x = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
                    for v, (n, vae) in enumerate(vaes.items()):
                        r = vae.decode(vae.encode(x).latent_dist.mode()).sample.clamp(-1, 1)
                        d = r - x
                        E[a + j, v, 0] = d.pow(2).mean().item()
                        E[a + j, v, 1] = F.conv2d(d, lap, padding=1, groups=3).pow(2).mean().item()
                if (a // 16) % 50 == 0:
                    print(f"  {a + 16}/{len(idx)}", flush=True)
        np.savez(AUS, idx=idx, E=E)
    E = np.load(AUS)["E"]
    ok = ~np.isnan(E).any((1, 2))
    q, y = p.quelle[idx], p.label[idx].astype(int)
    print(f"{int(ok.sum())} Bilder mit Fehlern\n")
    print(f"{'Score':<22} {'Band AUC':>9} {'Klicks AUC':>11}")
    for name, s in [("SDXL mse", -E[:, 0, 0]), ("SDXL Hochpass", -E[:, 0, 1]),
                    ("SD1.5 mse", -E[:, 1, 0]), ("SD1.5 Hochpass", -E[:, 1, 1]),
                    ("min beide mse", -E[:, :, 0].min(1)), ("min beide Hochpass", -E[:, :, 1].min(1)),
                    ("SDXL/SD1.5 Hochpass", -np.log(E[:, 0, 1] / E[:, 1, 1]))]:
        z = []
        for menge in (BAND, KLICK):
            m = ok & np.isin(q, menge)
            z.append(roc_auc_score(y[m], s[m]))
        print(f"{name:<22} {z[0]:9.3f} {z[1]:11.3f}")


if __name__ == "__main__":
    main()

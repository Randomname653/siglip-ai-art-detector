r"""wallhaven_sort_merkmale.py — SigLIP-2 features of the Wallhaven archive with its community purity labels, as the
training base for the sfw / sketchy / nsfw sorter (not for the AI detector, so the file date does not matter).

Layout <NAS>/wallhaven/{anime,general}/{sfw,sketchy,nsfw}/. All anime images, all general sketchy/nsfw, and a
random sample of general sfw (--general-sfw, it outnumbers everything else). Normalized as in production
(norm.normiere), unperturbed. Split by a hash of the Wallhaven id: 5 % test, 5 % val. Read-only on the archive;
features only, no image is copied. Also stores the photo probability (imgutils anime_real) per image, so
training can test with and without photos. Written in shards of 20,000 to daten/wh_sort/ (resumable).

    python wallhaven_sort_merkmale.py [--general-sfw 60000]
"""
import argparse
import io
import json
import os
import random
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from norm import normiere                        # noqa: E402
from pfade import NAS                            # noqa: E402
from pruefe import stapelrechner                 # noqa: E402

KL = ("sfw", "sketchy", "nsfw")
ENDUNGEN = (".jpg", ".jpeg", ".png", ".webp")
SCHARD = 20000


def split_von(name):
    r = zlib.crc32(name.encode()) % 20
    return "test" if r == 0 else "val" if r == 1 else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--general-sfw", type=int, default=60000)
    a = ap.parse_args()
    ziel = os.path.join(DATEN, "wh_sort")
    os.makedirs(ziel, exist_ok=True)
    liste_p = os.path.join(ziel, "liste.json")
    if os.path.exists(liste_p):
        liste = json.load(open(liste_p, encoding="utf-8"))
    else:
        rng = random.Random(7)
        liste = []
        for kat in ("anime", "general"):
            for k in KL:
                d = f"{NAS}/wallhaven/{kat}/{k}"
                fs = sorted(f for f in os.listdir(d) if f.lower().endswith(ENDUNGEN))
                if kat == "general" and k == "sfw" and len(fs) > a.general_sfw:
                    fs = sorted(rng.sample(fs, a.general_sfw))
                liste += [[f"{d}/{f}", kat, k, split_von(f)] for f in fs]
                print(f"  {kat}/{k}: {len(fs)}", flush=True)
        json.dump(liste, open(liste_p, "w", encoding="utf-8"))
    print(f"{len(liste)} Bilder, {(len(liste) + SCHARD - 1) // SCHARD} Bloecke", flush=True)
    rechner = stapelrechner(["siglip_mid"])
    from imgutils.validate import anime_real

    def laden(p):
        """normiertes Bild + Foto-Wahrscheinlichkeit (imgutils anime_real, wie das Foto-Gate der Produktion) —
        damit sich im Training testen laesst, ob Fotos (vor allem in 'general') helfen oder stoeren."""
        try:
            im = Image.open(io.BytesIO(normiere(p)[0])).convert("RGB")
        except Exception:
            return None
        try:
            lab, sc = anime_real(im)
            foto = float(sc if lab == "real" else 1 - sc)
        except Exception:
            foto = -1.0
        return im, foto
    t0 = time.time()
    n_neu = 0
    for b in range(0, len(liste), SCHARD):
        datei = os.path.join(ziel, f"block_{b // SCHARD:03d}.npz")
        if os.path.exists(datei):
            continue
        teil = liste[b:b + SCHARD]
        X, ok, fotos = [], [], []
        with ThreadPoolExecutor(12) as ex:
            for s in range(0, len(teil), 64):
                bs = list(ex.map(laden, [z[0] for z in teil[s:s + 64]]))
                gute = [x[0] for x in bs if x is not None]
                if gute:
                    X.append(rechner["siglip_mid"](gute, ex).astype(np.float16))
                ok += [x is not None for x in bs]
                fotos += [x[1] for x in bs if x is not None]
                n_neu += len(bs)
                if (s // 64) % 50 == 0:
                    el = time.time() - t0
                    print(f"  {b + s + len(bs)}/{len(liste)}  {n_neu / el:.0f}/s  Rest "
                          f"{(len(liste) - b - s) / max(1e-6, n_neu / el) / 60:.0f} min", flush=True)
        ok = np.array(ok)
        np.savez(datei, X=np.concatenate(X), idx=np.arange(b, b + len(teil))[ok], foto=np.array(fotos, np.float32))
    print("FERTIG", flush=True)


if __name__ == "__main__":
    main()

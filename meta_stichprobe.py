r"""meta_stichprobe.py — (15.11.2026) Tragen die PNG-Dokumente in Kanaele Generator-Metadaten? Nur lesen.

Prueft PNG-Textchunks (A1111 'parameters', NovelAI 'Comment'/'Software', ComfyUI 'prompt'/'workflow') und
NovelAI-Stealth-pnginfo (LSB des Alphakanals, spaltenweise, Magic 'stealth_png'). Gibt nur Zaehler aus.

    python meta_stichprobe.py [--n 3000]
"""
import argparse
import collections
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfade import PROJEKT                        # noqa: E402

KANAELE = os.path.join(PROJEKT, "Kanaele")

Image.MAX_IMAGE_PIXELS = None


def stealth(im):
    if im.mode != "RGBA":
        return False
    a = np.asarray(im.getchannel("A"))
    bits = (a.T.ravel()[:15 * 8] & 1)
    s = np.packbits(bits).tobytes()
    return s.startswith(b"stealth_png")


def software(p):
    try:
        with Image.open(p) as im:
            return str({k.lower(): v for k, v in im.info.items()}.get("software", ""))[:60]
    except Exception:
        return ""


def pruefe(p):
    try:
        with Image.open(p) as im:
            info = {k.lower() for k in im.info}
            if "parameters" in info:
                return "a1111"
            if str(im.info.get("Software", "")).startswith("NovelAI"):   # Comment+Software allein traf gd-jpeg-PNGs (29.11.)
                return "novelai"
            if "prompt" in info or "workflow" in info:
                return "comfyui"
            if stealth(im):
                return "novelai_stealth"
            return "rgba_ohne" if im.mode == "RGBA" else "ohne"
    except Exception:
        return "fehler"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--alle", action="store_true", help="alle PNG pruefen, Treffer nach daten/png_metadaten.json")
    a = ap.parse_args()
    pfade = []
    for wurzel, _, dateien in os.walk(KANAELE):
        pfade += [os.path.join(wurzel, d) for d in dateien if d.lower().endswith(".png")]
    random.Random(0).shuffle(pfade)
    if a.alle:
        import json
        from concurrent.futures import ProcessPoolExecutor
        from lesen import DATEN
        with ProcessPoolExecutor(8) as ex:
            erg = list(ex.map(pruefe, pfade, chunksize=64))
        sw = collections.Counter()
        treffer = []
        for pf, r in zip(pfade, erg):
            if r in ("a1111", "novelai", "comfyui", "novelai_stealth"):
                treffer.append({"pfad": pf, "art": r})
        with ProcessPoolExecutor(8) as ex:
            for s_ in ex.map(software, pfade, chunksize=64):
                sw[s_] += 1
        json.dump({"treffer": treffer, "zaehler": collections.Counter(erg), "software": sw.most_common(40)},
                  open(os.path.join(DATEN, "png_metadaten.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(len(pfade), "PNG:", dict(collections.Counter(erg)))
        print("Software-Chunks:", sw.most_common(15))
        return
    zaehler, je_kanal = collections.Counter(), collections.defaultdict(collections.Counter)
    for p in pfade[:a.n]:
        r = pruefe(p)
        zaehler[r] += 1
        je_kanal[os.path.relpath(p, KANAELE).split(os.sep)[0]][r] += 1
    print(f"{len(pfade)} PNG, Stichprobe {min(a.n, len(pfade))}: {dict(zaehler)}")
    treffer = {k: v for k, v in je_kanal.items() if sum(v[x] for x in ("a1111", "novelai", "comfyui", "novelai_stealth"))}
    print(f"Kanaele mit Metadaten-Treffern: {len(treffer)} von {len(je_kanal)}")
    for k, v in sorted(treffer.items(), key=lambda kv: -sum(kv[1].values()))[:15]:
        print("  ", k[:40], dict(v))


if __name__ == "__main__":
    main()

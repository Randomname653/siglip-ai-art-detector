r"""img2img_seite.py — HTML-Seite: zufaellige ~10 % der Pilot-Paare nebeneinander (Original | Kopie), mit Scores falls
bewertet (scores.npz). Bilder eingebettet (verkleinert), die Seite ist eigenstaendig.

    python img2img_seite.py [--anteil 0.1] -> daten/img2img_paare.html
"""
import argparse
import base64
import html
import io
import json
import os
import random
import sys

import numpy as np
from PIL import Image

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
from img2img_pilot import AUS, MANIFEST                 # noqa: E402


def daumen(p, h=560):
    im = Image.open(p).convert("RGB")
    im = im.resize((max(1, round(im.width * h / im.height)), h), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anteil", type=float, default=0.1)
    a = ap.parse_args()
    E = [json.loads(z) for z in open(MANIFEST, encoding="utf-8")]
    wahl = random.Random(7).sample(E, max(1, round(len(E) * a.anteil)))
    wahl.sort(key=lambda e: (e["modell"], e["staerke"]))
    S = {}
    if os.path.exists(f"{AUS}/scores.npz"):
        z = np.load(f"{AUS}/scores.npz")
        idx = {str(p): i for i, p in enumerate(z["pfad"])}
        S = {k: (z[k], idx) for k in z.files if k != "pfad"}

    def sc(p):
        if not S:
            return ""
        t = []
        for k, (v, idx) in S.items():
            x = v[idx[p]] if p in idx else np.nan
            t.append(f"{k} {'–' if np.isnan(x) else (f'{x:.3f}' if k == 'p8sx' else f'{x:+.2f}')}")
        return " · ".join(t)

    karten = []
    for e in wahl:
        karten.append(
            f"<section><div class='kopf'><b>{html.escape(e['modell'])}</b> · Stärke {e['staerke']:.2f}"
            f" · {html.escape(os.path.basename(e['original']))}</div><div class='paar'>"
            f"<figure><img src='{daumen(e['original'])}'><figcaption>Original (Mensch)<br><span>{sc(e['original'])}"
            f"</span></figcaption></figure>"
            f"<figure><img src='{daumen(e['kopie'])}'><figcaption>Kopie (KI)<br><span>{sc(e['kopie'])}</span>"
            f"</figcaption></figure></div></section>")
    hinweis = ("Scores: p8sx = Wahrscheinlichkeit, v4/lora = Logit bzw. z-Wert (hoeher = eher KI)." if S
               else "Noch ohne Scores (Auswertung laeuft).")
    seite = ("<!doctype html><meta charset='utf-8'><title>img2img-Pilot: Paare</title><style>"
             "body{margin:0;padding:16px 20px;background:#141519;color:#e6e6ea;font:13px/1.45 system-ui,sans-serif}"
             "h1{font-size:17px;margin:0 0 4px}.sub{color:#9a9ca6;margin-bottom:16px}"
             "section{margin-bottom:22px;border-top:1px solid #2a2c33;padding-top:8px}.kopf{color:#f0b765;margin-bottom:6px}"
             ".paar{display:flex;gap:12px;flex-wrap:wrap}figure{margin:0}img{height:560px;max-width:100%;"
             "object-fit:contain;border-radius:4px;background:#0c0d10}figcaption{font-size:12px;color:#c9cbd3}"
             "figcaption span{color:#8d909a}</style>"
             f"<h1>img2img-Pilot: {len(wahl)} zufällige von {len(E)} Paaren</h1>"
             f"<div class='sub'>Links menschliches Original aus den Testklicks, rechts die Kopie desselben Bilds "
             f"(img2img, WD14-Tags als Prompt, Telegram-JPEG). {hinweis}</div>" + "".join(karten))
    ziel = os.path.join(HIER, "daten", "img2img_paare.html")
    open(ziel, "w", encoding="utf-8").write(seite)
    print(ziel, len(wahl), "Paare")


if __name__ == "__main__":
    main()

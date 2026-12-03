r"""img2img_vorschau.py — Kontaktbogen Original | Kopie fuer die ersten N Pilot-Paare (nur Ansicht).

    python img2img_vorschau.py [--n 10] -> daten/img2img_vorschau.jpg
"""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
from img2img_pilot import MANIFEST                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    E = [json.loads(z) for z in open(MANIFEST, encoding="utf-8")][:a.n]
    H = 520
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    zeilen = []
    for e in E:
        o, k = Image.open(e["original"]).convert("RGB"), Image.open(e["kopie"]).convert("RGB")
        o = o.resize((round(o.width * H / o.height), H), Image.LANCZOS)
        k = k.resize((round(k.width * H / k.height), H), Image.LANCZOS)
        z = Image.new("RGB", (o.width + k.width + 30, H + 36), (24, 24, 28))
        z.paste(o, (0, 36))
        z.paste(k, (o.width + 30, 36))
        d = ImageDraw.Draw(z)
        d.text((4, 6), "Original (Mensch)", fill=(200, 200, 200), font=font)
        d.text((o.width + 34, 6), f"{e['modell']}  Staerke {e['staerke']:.2f}", fill=(255, 190, 90), font=font)
        zeilen.append(z)
    breite = max(z.width for z in zeilen)
    bogen = Image.new("RGB", (breite, sum(z.height + 12 for z in zeilen)), (12, 12, 14))
    y = 0
    for z in zeilen:
        bogen.paste(z, (0, y))
        y += z.height + 12
    ziel = os.path.join(HIER, "daten", "img2img_vorschau.jpg")
    bogen.save(ziel, quality=88)
    print(ziel, bogen.size)


if __name__ == "__main__":
    main()

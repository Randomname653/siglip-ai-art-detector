r"""png_scan.py — (29.11.2026) Voller Scan aller PNG in Kanaele auf Generator-Metadaten. Nur lesen, fortsetzbar.

Wie meta_stichprobe.py (A1111 'parameters', NovelAI 'Comment'+'Software', ComfyUI 'prompt'/'workflow',
NovelAI-Stealth im Alpha-LSB), dazu der 'Software'-Eintrag. Gedrosselt (3 Prozesse), damit Review und andere
Laeufe auf D: nicht ausgebremst werden. Ergebnis zeilenweise nach daten/png_scan.jsonl (je Datei eine Zeile;
beim Neustart werden erledigte Dateien uebersprungen).

    python png_scan.py [--prozesse 3]
    python png_scan.py --bericht
"""
import argparse
import collections
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from meta_stichprobe import stealth              # noqa: E402
from pfade import PROJEKT                        # noqa: E402

WURZEL = os.path.join(PROJEKT, "Kanaele")
AUS = os.path.join(DATEN, "png_scan.jsonl")
TREFFER = ("a1111", "novelai", "comfyui", "novelai_stealth")


def eins(p):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(p) as im:
            info = {k.lower(): v for k, v in im.info.items()}
            sw = str(info.get("software", ""))[:60]
            if "parameters" in info:
                art = "a1111"
            elif str(info.get("software", "")).startswith("NovelAI"):   # nur Comment+Software traf gd-jpeg-PNGs (29.11.)
                art = "novelai"
            elif "prompt" in info or "workflow" in info:
                art = "comfyui"
            elif im.mode == "RGBA" and stealth(im):
                art = "novelai_stealth"
            else:
                art = "rgba_ohne" if im.mode == "RGBA" else "ohne"
    except Exception:
        art, sw = "fehler", ""
    return {"pfad": p, "art": art, "software": sw}


def bericht():
    Z = [json.loads(z) for z in open(AUS, encoding="utf-8")]
    print(f"{len(Z)} PNG geprueft: {dict(collections.Counter(z['art'] for z in Z))}")
    t = [z for z in Z if z["art"] in TREFFER]
    jk = collections.Counter(os.path.relpath(z["pfad"], WURZEL).split(os.sep)[0] for z in t)
    print(f"Treffer {len(t)} in {len(jk)} Ordnern:")
    for k, v in jk.most_common(20):
        print(f"   {v:5d}  {k[:50]}")
    print("Software-Eintraege:", collections.Counter(z["software"] for z in Z if z["software"]).most_common(15))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=3)
    ap.add_argument("--bericht", action="store_true")
    a = ap.parse_args()
    if a.bericht:
        return bericht()
    erledigt = set()
    if os.path.exists(AUS):
        erledigt = {json.loads(z)["pfad"] for z in open(AUS, encoding="utf-8")}
    pfade = []
    for wurzel, _, dateien in os.walk(WURZEL):
        pfade += [os.path.join(wurzel, d) for d in dateien if d.lower().endswith(".png")]
    offen = [p for p in pfade if p not in erledigt]
    print(f"{len(pfade)} PNG, davon {len(offen)} offen", flush=True)
    with ProcessPoolExecutor(a.prozesse) as ex, open(AUS, "a", encoding="utf-8") as f:
        for i, z in enumerate(ex.map(eins, offen, chunksize=32), 1):
            f.write(json.dumps(z, ensure_ascii=False) + "\n")
            if i % 2000 == 0:
                f.flush()
                print(f"  {i}/{len(offen)}", flush=True)
    print("FERTIG", flush=True)
    bericht()


if __name__ == "__main__":
    main()

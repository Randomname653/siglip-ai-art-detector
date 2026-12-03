r"""band_lora_score.py — (03.12.2026) LoRA-paare-Score fuer alle offenen Band-Bilder (fuer review_rang, Live-Kandidat).

Gemessen (mess_zufall.py): LoRA-paare + v4 + 0,25*p8sx auf 402 unverzerrten Klicks 0,935 vs live 0,922 (+0,013 [+0,002; +0,025]).
Ausgabe: <DATASETS>/lora_test/band_lora_paare.json  {pfad_klein: logit}  (+ Mittel/Std fuer die z-Normierung)

    python band_lora_score.py [--name paare]
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lora_test as LT                                    # noqa: E402
from band_merkmale import LISTE                           # noqa: E402
from nativ8 import ausschnitte8                           # noqa: E402


def sicher(p):
    """ausschnitte8 ohne Absturz (03.12.: ein 13408x9247-Bild sprengte den RAM bei 18k/32k, alles war verloren)."""
    try:
        return ausschnitte8(p)
    except Exception as e:                                  # MemoryError ist eine Exception
        print(f"  uebersprungen {os.path.basename(p)}: {type(e).__name__}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="paare")
    a = ap.parse_args()
    liste = json.load(open(LISTE, encoding="utf-8"))
    pfade = [e["pfad"] for e in liste if os.path.exists(e["pfad"])]
    print(f"Band {len(liste)}, vorhanden {len(pfade)}", flush=True)
    netz = LT.Netz(16).cuda()
    r = netz.load_state_dict(torch.load(f"{LT.AUSG}/lora_{a.name}.pt", map_location="cuda"), strict=False)
    assert not r.unexpected_keys
    netz.eval()
    out, t0 = {}, time.time()
    with ThreadPoolExecutor(10) as ex, torch.no_grad():
        for i, (p, c) in enumerate(zip(pfade, ex.map(sicher, pfade))):
            if c is not None and len(c):
                out[p.lower()] = round(float(netz(LT.norm(c)).float().mean()), 4)
            if i % 2000 == 0:
                json.dump(out, open(f"{LT.AUSG}/band_lora_{a.name}_teil.json", "w", encoding="utf-8"))
                print(f"  {i}/{len(pfade)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    v = np.array(list(out.values()))
    ziel = f"{LT.AUSG}/band_lora_{a.name}.json"
    json.dump(dict(modell=f"lora_{a.name}", mittel=float(v.mean()), std=float(v.std()), scores=out),
              open(ziel, "w", encoding="utf-8"))
    print(f"FERTIG {len(out)} Scores -> {ziel}", flush=True)


if __name__ == "__main__":
    main()

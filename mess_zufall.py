r"""mess_zufall.py — (03.12.2026) v4 vs. LoRA a / LoRA paare auf dem unverzerrten Testsatz.

Testsaetze: alt = Klicks vor STICHTAG (179, Ranking-frei), zufall = Klicks auf zufall_review/liste.json,
alt+zufall = beide (beide unverzerrt). Gespeicherte LoRA-Gewichte werden neu auf allen Testbildern gerechnet.
Bootstrap (gepaart, 2000x) fuer die Differenz gegen v4+p8 (= live).

    python mess_zufall.py
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lora_test as LT                                    # noqa: E402
from band_pixiv_test import n                             # noqa: E402
from nativ8 import ausschnitte8                           # noqa: E402
from pfade import DATASETS                                # noqa: E402


def z(v):
    return (v - np.nanmean(v)) / np.nanstd(v)


def main():
    _, test = LT.daten(ohne_dl=False, n_paare=0)
    zl = json.load(open(f"{DATASETS}/zufall_review/liste.json", encoding="utf-8"))
    zn = {n(e["pfad"]) for e in zl}
    zuf = np.array([n(p) in zn for p in test["pfad"]])
    print("Test-Ausschnitte laden ...", flush=True)
    with ThreadPoolExecutor(10) as ex:
        crops = list(ex.map(ausschnitte8, test["pfad"]))
    s = {}
    for name in ("a", "paare"):
        netz = LT.Netz(16).cuda()
        sd = torch.load(f"{LT.AUSG}/lora_{name}.pt", map_location="cuda")
        fehlt = netz.load_state_dict(sd, strict=False)
        assert not fehlt.unexpected_keys, fehlt.unexpected_keys
        s[name] = LT.bewerten(netz, crops)
        del netz
        torch.cuda.empty_cache()
        print(f"lora_{name} gerechnet", flush=True)
    y = test["y"]
    p8 = test["p8"].clip(1e-6, 1 - 1e-6)
    zp = (np.log(p8 / (1 - p8)) - 3.67) / 2.64
    zv = z(test["v4"])
    var = {"p8": zp, "v4+p8 (live)": zv + 0.25 * zp,
           "loraA": z(s["a"]), "loraA+v4+p8": z(s["a"]) + zv + 0.25 * zp,
           "loraP": z(s["paare"]), "loraP+p8": z(s["paare"]) + 0.25 * zp,
           "loraP+v4+p8": z(s["paare"]) + zv + 0.25 * zp}
    ok = ~np.isnan(s["a"]) & ~np.isnan(s["paare"])
    alt = ~test["spaet"]
    masken = {"alt": alt & ok, "zufall": zuf & ok, "alt+zufall": (alt | zuf) & ok}
    rng = np.random.default_rng(0)
    erg = {}
    for mn, m in masken.items():
        idx = np.flatnonzero(m)
        yy = y[idx]
        print(f"\n== {mn}: {len(idx)} Bilder, KI {int(yy.sum())}, Mensch {int((1 - yy).sum())}")
        bs = [rng.choice(idx, len(idx)) for _ in range(2000)]
        bs = [b for b in bs if 0 < y[b].sum() < len(b)]
        ref = var["v4+p8 (live)"]
        for vn, v in var.items():
            auc = roc_auc_score(yy, v[idx])
            d = np.array([roc_auc_score(y[b], v[b]) - roc_auc_score(y[b], ref[b]) for b in bs])
            lo, hi = np.percentile(d, [2.5, 97.5])
            print(f"  {vn:<14} AUC {auc:.3f}   vs live {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  "
                  f"P(besser) {(d > 0).mean():.2f}", flush=True)
            erg[f"{mn}:{vn}"] = dict(auc=round(auc, 4), diff=round(float(d.mean()), 4),
                                     ki95=[round(float(lo), 4), round(float(hi), 4)])
    np.savez(f"{LT.AUSG}/mess_zufall_scores.npz", pfad=np.array(test["pfad"]), loraA=s["a"], loraP=s["paare"],
             v4=test["v4"], p8=test["p8"], y=y, spaet=test["spaet"], zufall=zuf, kanal=test["kanal"])
    json.dump(erg, open(f"{LT.AUSG}/mess_zufall.json", "w"), indent=1)
    print("FERTIG", flush=True)


if __name__ == "__main__":
    main()

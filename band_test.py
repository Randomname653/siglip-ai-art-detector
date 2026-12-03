r"""band_test.py — Koepfe auf dem Test-Split der Band-Bilder mit Danbooru-Beleg (Pack p11z, bandquellen.py).

Das sind Telegram-Bilder, die p8sx ins Band (0.5..0.9999) gestellt hat; Mensch = datiertes Original / sauberer
Vor-KI-Kuenstler, KI = Danbooru-KI-Tag. Split je Kuenstler, also nie im Training gesehen. Gemessen je Kopf bei
seiner eigenen 1-%-Schwelle (kalibriere.py, gleiche Kalibriergruppen): Anteil der Menschen ueber der Schwelle
(Fehlalarm im Band), Anteil der KI ueber der Schwelle (Treffer), AUC. Zusaetzlich: Menschen-FA, wenn die Schwelle
so gelegt wird, dass die Treffer auf den Band-KI gleich sind wie bei p8sx.

    python band_test.py p8sx p11x [--pack p11z]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from danbooru_test import bewerte, koepfe_von     # noqa: E402
from lesen import DATEN, Pack                      # noqa: E402
from p2_test import merkmale                       # noqa: E402
from train import auc                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("koepfe", nargs="+")
    ap.add_argument("--pack", default="p11z")
    a = ap.parse_args()
    p = Pack(a.pack)
    try:
        X, ok = merkmale(a.pack, "test")
    except IndexError:          # nur SigLIP eingebettet (merkmale erwartet RG_ALLE ohne Luecke von vorn)
        X = np.load(os.path.join(DATEN, f"emb_siglip_mid_{a.pack}_test.npy"), mmap_mode="r")
        ok = np.load(os.path.join(DATEN, f"emb_siglip_mid_{a.pack}_test_ok.npy"))
    wd = np.load(os.path.join(DATEN, f"{a.pack}_wd.npz"))
    basis = ok & p.ok & ~wd["gesperrt"] & (p.split == "test")
    familien = {"Band mit Danbooru-Beleg": ("bandquellen", "bandquellen_ki"),
                "Review-Klicks": ("tg_klick_mensch", "tg_klick_ki"),
                "Band + Klicks zusammen": ("bandquellen", "bandquellen_ki", "tg_klick_mensch", "tg_klick_ki")}
    koepfe = {tag: koepfe_von(tag) for tag in a.koepfe}
    for fam, qs in familien.items():
        i = np.flatnonzero(basis & np.isin(p.quelle, qs))
        y = p.label[i]
        if (y == 0).sum() == 0 or (y == 1).sum() == 0:
            continue
        print(f"\n== {fam}: {int((y == 0).sum())} Menschen, {int((y == 1).sum())} KI (Test-Split, nie trainiert)")
        erg = {}
        for tag, k in koepfe.items():
            s = bewerte(np.asarray(X[i]), k)
            t = float(k[0]["schwelle_1"])
            erg[tag] = s
            print(f"{tag:<8} AUC {auc(s, y):.4f}  | 1-%-Schwelle {t:+.2f}: Menschen drueber "
                  f"{np.mean(s[y == 0] > t):6.1%}  KI drueber {np.mean(s[y == 1] > t):6.1%}")
        ref = a.koepfe[0]
        tpr = np.mean(erg[ref][y == 1] > float(koepfe[ref][0]["schwelle_1"]))
        for tag, s in erg.items():
            t = np.quantile(s[y == 1], 1 - tpr)
            print(f"{tag:<8} bei gleichem KI-Treffer {tpr:.1%} wie {ref}: Menschen drueber {np.mean(s[y == 0] > t):6.1%}")

if __name__ == "__main__":
    main()

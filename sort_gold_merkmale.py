r"""sort_gold_merkmale.py — features of the gold-labelled images (sort_gold.db): SigLIP-2 (siglip_mid, normalized as
in production) and WD14 tags (imagesort.featurize), plus the four WD rating probabilities. -> daten/sort_gold_merkmale.npz

    python sort_gold_merkmale.py
"""
import io
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from lesen import DATEN                          # noqa: E402
from norm import normiere                        # noqa: E402
from pruefe import stapelrechner                 # noqa: E402


def main():
    from imgutils.tagging import get_wd14_tags
    import imagesort as I
    c = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    rows = c.execute("SELECT path, label FROM gold ORDER BY path").fetchall()
    rechner = stapelrechner(["siglip_mid"])
    with ThreadPoolExecutor(8) as ex:
        bilder = list(ex.map(lambda r: Image.open(io.BytesIO(normiere(r[0])[0])).convert("RGB"), rows))
        X = np.concatenate([rechner["siglip_mid"](bilder[s:s + 32], ex) for s in range(0, len(bilder), 32)])
    tags, ratings = [], []
    for p, _ in rows:
        rating, gen, chars = get_wd14_tags(p, model_name=I.MODEL_NAME)
        tags.append(I.featurize(rating, gen, chars))
        ratings.append([rating.get(k, 0.0) for k in ("general", "sensitive", "questionable", "explicit")])
    np.savez(os.path.join(DATEN, "sort_gold_merkmale.npz"), X=X.astype(np.float16), pfade=np.array([r[0] for r in rows]),
             labels=np.array([r[1] for r in rows]), ratings=np.array(ratings, np.float32),
             tags=np.array([json.dumps(t) for t in tags]))
    print(f"FERTIG {len(rows)} Gold-Bilder")


if __name__ == "__main__":
    main()

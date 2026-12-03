r"""repost_test.py — Diagnose D3 (15.11.2026): Original gegen Telegram-Repost.

Frage: Trennt p8sx Mensch und KI auf den Danbooru-ORIGINALEN der Band-Bilder, aber nicht auf den Telegram-
Reposts? Dann zerstoert die Telegram-Verarbeitung das Signal (-> Telegram-Simulation, Feintuning lohnen sich).
Trennt er auch auf den Originalen nicht, liegt es am Inhalt (-> Quellen/Belege bleiben der Hebel).

Drei Arme je Bildpaar, alles mit exakt der Scanner-Vorverarbeitung (pruefe.vorbereiten: norm.normiere 512 q95):
  repost     die Telegram-Datei aus Kanaele
  original   die Datei von Danbooru (file_url)
  simuliert  das Original durch eine Telegram-Simulation (lange Kante <= 1280, JPEG q87 4:2:0) — prueft,
             ob die Simulation das Verhalten des echten Reposts trifft (D4)

Auswahl: Band-Bilder mit Danbooru-Beleg aus bandquellen/manifest.jsonl (Schutz auf Booru-Tags schon bestanden),
alle KI, alle datierten Originale (mensch_beleg), eine Stichprobe Kuenstler-Alibi. Originale werden zusaetzlich
per WD-Tags geprueft (schutz.py); Treffer werden geloescht (Labor-Download, keine User-Datei) und nie bewertet.

    python repost_test.py --laden          Originale holen (Danbooru-API, Konto, ~1 Abfrage je 100 Posts)
    python repost_test.py --bewerten       drei Arme bewerten, Bericht
"""
import argparse
import collections
import io
import json
import os
import random
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schutz                                    # noqa: E402
from bandquellen import KEY, ORDNER, ZIEL        # noqa: E402
from lesen import DATEN                          # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ORIG = f"{ORDNER}/originale"
SIM = f"{ORDNER}/originale_sim"
AUSWAHL = f"{ORDNER}/repost_auswahl.json"
N_ALIBI = 300


def auswahl():
    Z = [json.loads(z) for z in open(ZIEL, encoding="utf-8")]
    Z = [e for e in Z if not e.get("grund") and e.get("danbooru_id")]
    rng = random.Random(0)
    ki = [e for e in Z if e["label"] == 1]
    beleg = [e for e in Z if e["art"] == "mensch_beleg"]
    alibi = [e for e in Z if e["art"] == "mensch_kuenstler_alibi"]
    rng.shuffle(alibi)
    return ki + beleg + alibi[:N_ALIBI]


def laden():
    import requests
    with open(KEY, encoding="utf-8") as f:
        login, key = f.read().strip().split(":", 1)
    A = auswahl()
    ids = sorted({int(e["danbooru_id"]) for e in A})
    urls = {}
    for a in range(0, len(ids), 100):
        r = requests.get("https://danbooru.donmai.us/posts.json", auth=(login, key), timeout=60,
                         params={"tags": "id:" + ",".join(map(str, ids[a:a + 100])), "limit": 100,
                                 "only": "id,file_url,file_ext"},
                         headers={"User-Agent": "imagesort/1.0 (private use)"})
        if r.status_code != 200:
            print("Abbruch posts.json, Status", r.status_code)
            return
        for d in r.json():
            if d.get("file_url") and d.get("file_ext") in ("jpg", "jpeg", "png", "webp"):
                urls[d["id"]] = (d["file_url"], d["file_ext"])
        time.sleep(1.0)
    print(f"{len(urls)} von {len(ids)} Posts mit Bild-URL", flush=True)
    os.makedirs(ORIG, exist_ok=True)
    s = requests.Session()
    s.headers["User-Agent"] = "imagesort/1.0 (private use)"
    n = 0
    for i, (pid, (u, ext)) in enumerate(sorted(urls.items()), 1):
        ziel = os.path.join(ORIG, f"{pid}.{ext}")
        if os.path.exists(ziel):
            continue
        try:
            r = s.get(u, timeout=120)
            if r.status_code == 200:
                with open(ziel + ".tmp", "wb") as f:
                    f.write(r.content)
                os.replace(ziel + ".tmp", ziel)
                n += 1
        except Exception as e:
            print("  Fehler", pid, type(e).__name__, flush=True)
        if i % 100 == 0:
            print(f"  {i}/{len(urls)} geladen", flush=True)
        time.sleep(0.5)
    print(f"{n} neu geladen", flush=True)
    # Schutz: WD-Tags auf den Originalen (Booru-Tags sind schon geprueft)
    from imgutils.tagging import get_wd14_tags
    dateien = sorted(os.listdir(ORIG))
    gesperrt = 0
    for i, fn in enumerate(dateien, 1):
        p = os.path.join(ORIG, fn)
        try:
            r, g, ch = get_wd14_tags(p, model_name="EVA02_Large", general_threshold=schutz.SCHWELLE,
                                     character_threshold=0.75)
        except Exception:
            os.remove(p)
            continue
        rating = max(r, key=r.get)
        treffer = schutz.gesperrt_text(" ".join(ch).replace("_", " ")) if schutz.figurenregel_gilt(rating) else []
        if schutz.gesperrt_wd(g, r) or treffer:
            os.remove(p)
            gesperrt += 1
        if i % 200 == 0:
            print(f"  WD {i}/{len(dateien)}", flush=True)
    print(f"Schutz (WD) auf Originalen: {gesperrt} gesperrt und geloescht", flush=True)
    json.dump(A, open(AUSWAHL, "w", encoding="utf-8"))


def telegram_sim(quelle, ziel):
    with Image.open(quelle) as im:
        im = im.convert("RGB")
        w, h = im.size
        f = min(1.0, 1280 / max(w, h))
        if f < 1.0:
            im = im.resize((round(w * f), round(h * f)), Image.LANCZOS)
        im.save(ziel, "JPEG", quality=87, subsampling=2)


def bewerten(kopf):
    from concurrent.futures import ThreadPoolExecutor
    from danbooru_test import koepfe_von
    from kandidat import logit_stapel
    from pruefe import stapelrechner, vorbereiten
    from train import auc
    A = json.load(open(AUSWAHL, encoding="utf-8"))
    orig = {int(fn.split(".")[0]): os.path.join(ORIG, fn) for fn in os.listdir(ORIG) if not fn.endswith(".tmp")}
    os.makedirs(SIM, exist_ok=True)
    paare = []
    for e in A:
        o = orig.get(int(e["danbooru_id"]))
        if o and os.path.exists(e["datei"]):
            s = os.path.join(SIM, f"{e['danbooru_id']}.jpg")
            if not os.path.exists(s):
                try:
                    telegram_sim(o, s)
                except Exception:
                    continue
            paare.append((e, o, s))
    print(f"{len(paare)} Paare (Repost + Original + Simulation)", flush=True)
    koepfe = koepfe_von(kopf)
    rg = [str(r) for r in koepfe[0]["rueckgrate"]]
    rechner = stapelrechner(rg)
    s1 = float(koepfe[0]["schwelle_1"])

    def scores(pfade):
        out = {}
        with ThreadPoolExecutor(8) as ex:
            for a in range(0, len(pfade), 32):
                st = [x for x in ex.map(vorbereiten, pfade[a:a + 32]) if x[2] is not None]
                if not st:
                    continue
                X = np.concatenate([rechner[r]([b for _, _, b in st], ex) for r in rg], 1)
                z = np.mean([logit_stapel(X, k) for k in koepfe], 0)
                out.update({p: float(v) for (p, _, _), v in zip(st, z)})
        return out
    arme = {}
    for i, name in enumerate(("repost", "original", "simuliert")):
        arme[name] = scores([p[0]["datei"] if i == 0 else p[i] for p in paare])
        print(f"  {name}: {len(arme[name])} bewertet", flush=True)
    voll = [p for p in paare if p[0]["datei"] in arme["repost"] and p[1] in arme["original"] and p[2] in arme["simuliert"]]
    y = np.array([p[0]["label"] for p in voll])
    art = np.array([p[0]["art"] for p in voll])
    S = {"repost": np.array([arme["repost"][p[0]["datei"]] for p in voll]),
         "original": np.array([arme["original"][p[1]] for p in voll]),
         "simuliert": np.array([arme["simuliert"][p[2]] for p in voll])}
    print(f"\n{kopf}: {len(voll)} vollstaendige Paare — {int((y == 0).sum())} Menschen "
          f"({dict(collections.Counter(art[y == 0]))}), {int((y == 1).sum())} KI; 1-%-Schwelle {s1:+.2f}")
    print(f"{'Arm':<10} {'AUC alle':>9} {'AUC Beleg':>10} {'Mensch>S':>9} {'KI>S':>7} {'Median M':>9} {'Median KI':>10}")
    mb = (art == "mensch_beleg") | (y == 1)
    for n, s in S.items():
        print(f"{n:<10} {auc(s, y):9.3f} {auc(s[mb], y[mb]):10.3f} {np.mean(s[y == 0] > s1):9.1%} "
              f"{np.mean(s[y == 1] > s1):7.1%} {np.median(s[y == 0]):+9.2f} {np.median(s[y == 1]):+10.2f}")
    d = S["original"] - S["repost"]
    print(f"\nScore Original minus Repost: Menschen Median {np.median(d[y == 0]):+.2f}, KI Median {np.median(d[y == 1]):+.2f}")
    r = np.corrcoef(S["simuliert"], S["repost"])[0, 1]
    print(f"Simulation trifft Repost? Korrelation {r:.3f}, Median-Abstand {np.median(np.abs(S['simuliert'] - S['repost'])):.2f}"
          f" (Original-Repost {np.median(np.abs(d)):.2f})")
    json.dump({"paare": [(p[0]["datei"], p[1], p[2], p[0]["label"], p[0]["art"]) for p in voll],
               "scores": {k: v.tolist() for k, v in S.items()}},
              open(os.path.join(DATEN, f"repost_test_{kopf}.json"), "w", encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laden", action="store_true")
    ap.add_argument("--bewerten", action="store_true")
    ap.add_argument("--kopf", default="p8sx")
    a = ap.parse_args()
    if a.laden:
        laden()
    if a.bewerten:
        bewerten(a.kopf)


if __name__ == "__main__":
    main()

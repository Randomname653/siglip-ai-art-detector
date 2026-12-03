r"""band_extra.py — (01.12.2026) Neue Belege ausserhalb des Bands fuer den Band-Kopf.

Quellen (ki_belege_suche.py, ki_abgleich.py):
  KI     bildsuche*.jsonl urteil ki_beleg (Danbooru-ai-generated / Pixiv aiType 2 / ...)
         pixiv_namen.jsonl urteil ki (Pixiv-ID im Dateinamen, Werk als KI gekennzeichnet)
         zeitindex/ki_lokal.json (Pixel-Dublette eines lokalen KI-Datensatzes; telegram_ki = weich)
  Mensch bildsuche*.jsonl urteil mensch_beleg (datiertes Danbooru-Original)
         pixiv_namen.jsonl urteil ohne_ki (Werk vom Kuenstler als "nicht KI" markiert, aiType 1)
Ausgeschlossen: geklickte Bilder (Dateiname, wie band_pixiv_test), Bilder mit widerspruechlichen Belegen.
Bilder, die schon in band_merkmale stehen, bekommen keine neuen Merkmale (dort schon gerechnet).
WD-Schutz (tg_labels.schutz_wd) auf JEDEM neuen Bild vor dem Rechnen; Gesperrte fliegen raus, ohne Pfad.

Merkmale nur fuer den Kopf (BL = v2_16, v3_20), gleiche Ausschnitte wie band_merkmale:
  <DATASETS>/band_merkmale/extra/{liste.json, teil_NNNN.npz}

    python band_extra.py --liste      sammeln + WD-Schutz (GPU kurz) -> extra/liste.json
    python band_extra.py              Merkmale rechnen (GPU, fortsetzbar)
"""
import argparse
import collections
import glob
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from band_merkmale import LISTE as BAND_LISTE    # noqa: E402
from nativ8 import ausschnitte8                  # noqa: E402
from pfade import DATASETS                       # noqa: E402

ORDNER = f"{DATASETS}/band_merkmale/extra"
LISTE = f"{ORDNER}/liste.json"
KB = f"{DATASETS}/ki_belege"
TEIL = 500
BLOECKE = {"v2_16": 2048, "v3_20": 2048}


def name(p):
    return os.path.basename(os.path.normpath(p)).lower()


def schl(p):
    return os.path.normcase(os.path.normpath(p))


def sammeln():
    """-> {pfad_lower: dict(datei, label, quelle)} ohne Widersprueche."""
    roh = collections.defaultdict(list)
    for f in glob.glob(f"{KB}/bildsuche*.jsonl"):
        for z in open(f, encoding="utf-8"):
            e = json.loads(z)
            if e["urteil"] == "ki_beleg":
                roh[e["pfad"]].append((1, f"suche_{e.get('quelle') or 'danbooru'}_{e['topf']}"))
            elif e["urteil"] == "mensch_beleg":
                roh[e["pfad"]].append((0, f"suche_mensch_{e['topf']}"))
    if os.path.exists(f"{KB}/pixiv_namen.jsonl"):
        for z in open(f"{KB}/pixiv_namen.jsonl", encoding="utf-8"):
            e = json.loads(z)
            if e["urteil"] == "ki":
                roh[e["pfad"]].append((1, "pixiv_name_ki"))
            elif e["urteil"] == "ohne_ki":
                roh[e["pfad"]].append((0, "pixiv_name_ohne_ki"))
    for f in glob.glob(f"{KB}/links_*.jsonl"):          # link_ernte.py (XMP-Quell-Links), ohne mensch_schwach
        for z in open(f, encoding="utf-8"):
            e = json.loads(z)
            if e["urteil"] in ("ki", "mensch"):
                roh[e["pfad"]].append((int(e["urteil"] == "ki"), f"link_{e['dienst']}_{e['urteil']}"))
    lokal = f"{DATASETS}/zeitindex/ki_lokal.json"
    if os.path.exists(lokal):
        for e in json.load(open(lokal, encoding="utf-8")):
            roh[e["pfad"]].append((1, "lokal_weich" if e["quelle"] == "telegram_ki" else "lokal_hart"))
    # 02.12.: Downloads aus neue_ki_quellen.py — beim Laden schon WD-geprueft (Gesperrte nie gespeichert)
    vorab = set()
    for ordner, lab, q in (("novelai_v3", 1, "dl_novelai"), ("pixiv_ki_ranking", 1, "dl_pixiv_ki"),
                           ("pixiv_mensch_ranking", 0, "dl_pixiv_mensch"),
                           ("pixiv_ki_ranking_r18", 1, "dl_pixiv_ki_r18"),
                           ("pixiv_mensch_ranking_r18", 0, "dl_pixiv_mensch_r18")):
        mf = f"{DATASETS}/{ordner}/manifest.jsonl"
        if os.path.exists(mf):
            for z_ in open(mf, encoding="utf-8"):
                try:
                    e = json.loads(z_)
                except ValueError:                  # Download schreibt gerade die letzte Zeile
                    continue
                if e.get("datei") and os.path.exists(e["datei"]):
                    roh[e["datei"]].append((lab, q))
                    vorab.add(schl(e["datei"]))
    out, z = {}, collections.Counter()
    for p, v in roh.items():
        if len({lab for lab, _ in v}) > 1:
            z["widerspruch"] += 1
            continue
        out[schl(p)] = dict(datei=p, label=v[0][0], quelle=v[0][1])
        if schl(p) in vorab:
            out[schl(p)]["wd_vorab"] = True
    return out, z


def liste_bauen():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from band_pixiv_test import band_klicks
    from tg_labels import schutz_wd
    B, z = sammeln()
    kl = band_klicks()
    band = {schl(e["pfad"]) for e in json.load(open(BAND_LISTE, encoding="utf-8"))}
    alt = {}
    if os.path.exists(LISTE):                       # WD-Urteile frueherer Laeufe wiederverwenden
        alt = {schl(e["datei"]): e for e in json.load(open(LISTE, encoding="utf-8"))}
    neu, im_band = [], []
    for k, e in B.items():
        if name(k) in kl:
            z["geklickt"] += 1
        elif not os.path.exists(e["datei"]):
            z["fehlt"] += 1
        elif k in band:
            im_band.append(e)
        elif k in alt:
            if not alt[k].get("grund"):
                neu.append(alt[k] | e)
        else:
            neu.append(e)
    ib_alt = set()
    if os.path.exists(f"{ORDNER}/im_band.json"):
        ib_alt = {schl(e["datei"]) for e in json.load(open(f"{ORDNER}/im_band.json", encoding="utf-8")) if e.get("wd")}
    offen = [e for e in neu if schl(e["datei"]) not in alt and not e.get("wd_vorab")] + \
        [e for e in im_band if schl(e["datei"]) not in ib_alt]
    print(f"Belege: {len(B)}, davon im Band {len(im_band)}, ausserhalb {len(neu)} (WD offen {len(offen)}); {dict(z)}",
          flush=True)
    raus = set()
    if offen:
        kopie = [dict(e) for e in offen]
        n_sp = schutz_wd(kopie)                     # ersetzt Gesperrte durch {quelle, grund} (ohne Pfad)
        raus = {schl(offen[i]["datei"]) for i, e in enumerate(kopie) if e.get("grund")}
        print(f"WD-Schutz: {n_sp} gesperrt, {len(raus) - n_sp} nicht lesbar", flush=True)
        neu = [e for e in neu if schl(e["datei"]) not in raus]
    im_band = [dict(e, wd=True) for e in im_band if schl(e["datei"]) not in raus]
    neu.sort(key=lambda e: schl(e["datei"]))
    if os.path.exists(LISTE):                       # Reihenfolge der schon gerechneten Teile behalten
        teile = sorted(glob.glob(f"{ORDNER}/teil_*.npz"))
        if teile and len(np.load(teile[-1])["gut"]) < TEIL:      # angefangener letzter Teil -> neu rechnen
            os.makedirs(f"{DATASETS}/_zum_loeschen/band_extra", exist_ok=True)
            os.replace(teile[-1], f"{DATASETS}/_zum_loeschen/band_extra/{os.path.basename(teile.pop())}.{int(time.time())}")
        gerechnet = len(teile) * TEIL
        vorne = [e for e in json.load(open(LISTE, encoding="utf-8"))[:gerechnet]]
        vk = {schl(e["datei"]) for e in vorne}
        neu = vorne + [e for e in neu if schl(e["datei"]) not in vk]
    json.dump(neu, open(LISTE, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(im_band, open(f"{ORDNER}/im_band.json", "w", encoding="utf-8"), ensure_ascii=False)
    for nm, L in (("ausserhalb", neu), ("im Band", im_band)):
        print(f"  {nm}: {dict(collections.Counter(e['quelle'] for e in L))}")


def rechnen():
    import torch
    from transformers import AutoModel
    from nativ8 import K
    L = json.load(open(LISTE, encoding="utf-8"))
    v2 = AutoModel.from_pretrained("facebook/dinov2-large", dtype=torch.float16).cuda().eval()
    v3 = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m", dtype=torch.bfloat16).cuda().eval()
    nreg = int(getattr(v3.config, "num_register_tokens", 0))
    im_m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    o = (K - 384) // 2
    pfade = [e["datei"] for e in L]
    for t0 in range(0, len(pfade), TEIL):
        ziel = f"{ORDNER}/teil_{t0 // TEIL:04d}.npz"
        if os.path.exists(ziel):
            continue
        teil = pfade[t0:t0 + TEIL]
        F = {n: np.zeros((len(teil), d), np.float16) for n, d in BLOECKE.items()}
        gut = np.zeros(len(teil), bool)
        with ThreadPoolExecutor(8) as ex, torch.no_grad():
            for a in range(0, len(teil), 16):
                for j, c in enumerate(ex.map(ausschnitte8, teil[a:a + 16])):
                    if c is None:
                        continue
                    t = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).float() / 255.0
                    tc = t[:, :, o:o + 384, o:o + 384]
                    hd = v2(pixel_values=((t - im_m) / im_s).half(), output_hidden_states=True).hidden_states[16].float()
                    F["v2_16"][a + j] = torch.cat([hd[:, 0].mean(0), hd[:, 1:].mean((0, 1))]).cpu().numpy()
                    h = v3(pixel_values=((tc - im_m) / im_s).to(torch.bfloat16),
                           output_hidden_states=True).hidden_states[20].float()
                    F["v3_20"][a + j] = torch.cat([h[:, 0].mean(0), h[:, 1 + nreg:].mean((0, 1))]).cpu().numpy()
                    gut[a + j] = True
        np.savez(ziel + ".tmp.npz", gut=gut, **F)
        os.replace(ziel + ".tmp.npz", ziel)
        print(f"  {min(t0 + TEIL, len(pfade))}/{len(pfade)}", flush=True)
    print("FERTIG", flush=True)


def laden():
    """-> (liste, {block: array}, gut) ueber alle fertigen Teile."""
    L = json.load(open(LISTE, encoding="utf-8"))
    zs = [np.load(t) for t in sorted(glob.glob(f"{ORDNER}/teil_*.npz"))]
    n = sum(len(z["gut"]) for z in zs)
    return L[:n], {b: np.concatenate([z[b] for z in zs]) for b in BLOECKE}, np.concatenate([z["gut"] for z in zs])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--liste", action="store_true")
    a = ap.parse_args()
    os.makedirs(ORDNER, exist_ok=True)
    if a.liste:
        return liste_bauen()
    rechnen()


if __name__ == "__main__":
    main()

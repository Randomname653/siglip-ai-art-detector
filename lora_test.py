r"""lora_test.py — (02.12.2026) DINOv2-L bis Schicht 16 per LoRA nachtrainieren statt eingefrorener Merkmale.

Anlass: Der Band-Kopf (logistisch auf eingefrorenen DINOv2-16/DINOv3-20-Merkmalen) steht bei ~0,86 auf den alten
179 Klicks; mehr Belege (Links, NovelAI, Pixiv-Rankings) bewegen ihn nicht mehr -> Plateau liegt an den Merkmalen.

Modell: facebook/dinov2-large, nur Schichten 0-15 (= hidden_states[16] wie im Kopf), LoRA (r=16) auf query/value
aller 16 Schichten, Kopf = LayerNorm + Linear auf [CLS, Patch-Mittel]. Eingabe = native 392er-Ausschnitte
(nativ8.ausschnitte8, keine Skalierung), Training je Ausschnitt mit Bild-Label, Bildscore = Mittel der 8 Ausschnitte.
Training: Band-Belege (Danbooru/Pixiv, wie Kopf v4) + Belege ausserhalb des Bands (v4-Gruppen)
          + Downloads (NovelAI, Pixiv-Rankings), je Batch 50 % KI / 50 % Mensch, Quellgruppen gewichtet.
Test:     echte Band-Klicks (nie im Training), alte 179 (vor v3) getrennt, dazu innerhalb gemischter Kanaele;
          Vergleich mit Kopf v4 (gleiche Quellen) und Fusion mit p8sx (w=0,25) / Kopf v4.
WD-Schutz: alle Trainingsbilder stammen aus WD-geprueften Listen (band_extra, Downloads beim Laden geprueft).

    python lora_test.py [--schritte 2500] [--ohne-dl] [--name a]
"""
import argparse
import collections
import json
import os
import random
import sys
import threading
import queue
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
import band_extra                                         # noqa: E402
from band_kopf import BL, Kopf, belege                    # noqa: E402
from band_merkmale import laden                           # noqa: E402
from band_pixiv_test import band_klicks, n, neue_belege   # noqa: E402
from nativ8 import ausschnitte8, ausschnitte8_arr         # noqa: E402
from pfade import DATASETS, PROJEKT                       # noqa: E402

sys.path.insert(0, PROJEKT)
STICHTAG = "2026-12-01 08:34"
AUSG = f"{DATASETS}/lora_test"
KI_GEW = {"band": 0.35, "extra": 0.25, "nai": 0.2, "px": 0.2, "paar": 0.25}   # Anteil der KI-Ziehungen je Gruppe
M_GEW = {"band": 0.4, "extra": 0.35, "px": 0.25, "paar": 0.3}
# Wallhaven-Paare (lab/dataset, 02.12.): Generator-Bild aus den WD14-Tags eines menschlichen Wallhaven-Bilds (vor 2022).
# Ohne sd15/nai_v1 (lange Kante < 1024 -> Aufloesung verraet die Klasse); beide Seiten auf 1024 + Telegram-JPEG.
PAAR_MODELLE = ("anima", "animagine", "animepro_flux", "hdm_xut", "illustrious", "nai_v2", "noobai", "pony",
                "qwen_image", "sdxl_base", "wai_illustrious", "z_anime")


def gruppe(q):
    if q == "dl_novelai":
        return "nai"
    if q.startswith("dl_pixiv"):
        return "px"
    if q.startswith(("lokal", "link")):
        return None                                       # neutral gemessen, nicht im v4
    return "extra"


def klick_zeit():
    import sqlite3
    c = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    z = {n(p): ts for ts, d, p in c.execute("SELECT ts, decision, path FROM review_log ORDER BY id")
         if d in ("ai_confirmed", "kept_as_human")}
    c.close()
    return z


def paare(n_paare):
    """-> [(pfad, label, "paar")] fuer n_paare Wallhaven-Motive (Mensch + ein Generator-Bild), WD-geschuetzt, gecacht."""
    import sqlite3
    from pfade import V1_DB
    cache = f"{AUSG}/paare_{n_paare}.json"
    if os.path.exists(cache):
        return [tuple(t) for t in json.load(open(cache, encoding="utf-8"))]
    c = sqlite3.connect(f"file:{V1_DB}?mode=ro", uri=True)
    ph = ",".join("?" * len(PAAR_MODELLE))
    rows = c.execute(f"SELECT i.wh_id, i.local, g.local, g.model FROM images i JOIN generated g ON g.wh_id = i.wh_id "
                     f"WHERE g.model IN ({ph})", PAAR_MODELLE).fetchall()
    c.close()
    je = collections.defaultdict(list)
    for wh, neg, pos, m in rows:
        je[wh].append((neg, pos, m))
    ids = sorted(je)
    random.Random(1).shuffle(ids)
    wahl = []
    for wh in ids:
        neg, pos, m = random.Random(wh).choice(je[wh])
        if os.path.exists(neg) and os.path.exists(pos):
            wahl.append((wh, neg, pos, m))
        if len(wahl) == n_paare:
            break
    from tg_labels import schutz_wd
    zeilen = [dict(datei=x, quelle=f"paar_{i}") for i, (_, neg, pos, _) in enumerate(wahl) for x in (neg, pos)]
    n_sp = schutz_wd(zeilen)                        # Gesperrte -> {quelle, grund}; das Paar fliegt dann ganz raus
    raus = {e["quelle"] for e in zeilen if e.get("grund")}
    out = []
    for i, (_, neg, pos, m) in enumerate(wahl):
        if f"paar_{i}" not in raus:
            out += [(neg, 0, "paar"), (pos, 1, "paar")]
    print(f"Paare: {len(wahl)} gewaehlt, WD gesperrt {n_sp}, Paare raus {len(raus)}, bleiben {len(out) // 2}", flush=True)
    json.dump(out, open(cache, "w", encoding="utf-8"))
    return out


def tg_norm(pfad, kante=1024):
    """Lange Kante auf `kante` (nur verkleinern), dann Telegram-JPEG q87 4:2:0 im Speicher -> RGB-Array."""
    import io
    from PIL import Image
    try:
        with Image.open(pfad) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > kante:
                f = kante / max(w, h)
                im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=87, subsampling=2)
        buf.seek(0)
        with Image.open(buf) as j:
            return np.asarray(j.convert("RGB"))
    except Exception:
        return None


def laden_crops(t):
    if t[2] == "paar":
        x = tg_norm(t[0])
        return None if x is None else ausschnitte8_arr(x)
    return ausschnitte8(t[0])


def daten(ohne_dl, n_paare=0):
    """-> train [(pfad, label, gruppe)], test dict, v4-Kopf-Score auf dem Test."""
    import imagesort as I
    liste, F, gut = laden()
    B, _ = belege()
    pf = [e["pfad"].lower() for e in liste]
    kl = band_klicks()
    ki = [kl.get(n(e["pfad"])) for e in liste]
    anr = {e["datei"].lower() for e in neue_belege(liste, I)}
    basis = [i for i, p in enumerate(pf) if gut[i] and (p in B or p in anr) and ki[i] is None]
    y_basis = [B[pf[i]]["label"] if pf[i] in B else 1 for i in basis]
    train = [(liste[i]["pfad"], y, "band") for i, y in zip(basis, y_basis)]
    # Belege im Band (Merkmale in band_merkmale) und ausserhalb (band_extra)
    pos = {band_extra.schl(e["pfad"]): i for i, e in enumerate(liste)}
    bs = set(basis)
    ib = json.load(open(f"{band_extra.ORDNER}/im_band.json", encoding="utf-8"))
    ib_i = [(pos[band_extra.schl(e["datei"])], e) for e in ib if band_extra.schl(e["datei"]) in pos]
    ib_i = [(i, e) for i, e in ib_i if gut[i] and ki[i] is None and i not in bs and gruppe(e["quelle"]) == "extra"]
    train += [(liste[i]["pfad"], e["label"], "band") for i, e in ib_i]
    LX, FX, gX = band_extra.laden()
    for e, g in zip(LX, gX):
        gr = gruppe(e["quelle"])
        if g and gr and not (ohne_dl and gr in ("nai", "px")):
            train.append((e["datei"], e["label"], gr))
    if n_paare:
        train += paare(n_paare)
    # Kopf v4 (gleiche Belege ohne Downloads) als Vergleich
    xi = [j for j, (e, g) in enumerate(zip(LX, gX)) if g and gruppe(e["quelle"]) == "extra"]
    X = {b: np.concatenate([F[b][basis + [i for i, _ in ib_i]], FX[b][xi]]).astype(np.float32) for b in BL}
    y = np.array(y_basis + [e["label"] for _, e in ib_i] + [LX[j]["label"] for j in xi])
    kopf = Kopf().fit(X, y)
    te = [i for i in range(len(pf)) if gut[i] and ki[i] is not None]
    kz = klick_zeit()
    test = dict(pfad=[liste[i]["pfad"] for i in te], y=np.array([ki[i] for i in te]),
                kanal=np.array([liste[i]["kanal"] for i in te]),
                p8=np.array([liste[i]["p8sx"] for i in te], dtype=np.float64),
                spaet=np.array([kz.get(n(liste[i]["pfad"]), "") >= STICHTAG for i in te]),
                v4=kopf.score({b: F[b][te].astype(np.float32) for b in BL}), kopf=kopf)
    # "KI bestaetigt" hat die Datei nach _ai_quarantine verschoben (Name bleibt) -> aktuellen Pfad aus review_log
    import sqlite3
    tn = {n(p) for p in test["pfad"]}
    c = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    jetzt = {}
    for (p,) in c.execute("SELECT path FROM review_log ORDER BY id"):
        if n(p) in tn and os.path.exists(p):
            jetzt[n(p)] = p
    c.close()
    test["pfad"] = [p if os.path.exists(p) else jetzt.get(n(p), p) for p in test["pfad"]]
    fehlt = np.array([not os.path.exists(p) for p in test["pfad"]])
    print(f"Test-Dateien: {len(fehlt) - fehlt.sum()} gefunden, fehlen {fehlt.sum()} "
          f"(davon KI {int(test['y'][fehlt].sum())})", flush=True)
    # Sicherheitsnetz: kein Testbild (Dateiname) im Training
    vor = len(train)
    train = [t for t in train if n(t[0]) not in tn]
    print(f"Training {len(train)} (Namens-Kollision mit Test entfernt: {vor - len(train)}); Test {len(te)}", flush=True)
    print("  je Gruppe/Label:", dict(collections.Counter((g, y) for _, y, g in train)), flush=True)
    return train, test


class LoRA(nn.Module):
    def __init__(self, lin, r=16, alpha=32):
        super().__init__()
        self.lin = lin
        self.A = nn.Linear(lin.in_features, r, bias=False)
        self.B = nn.Linear(r, lin.out_features, bias=False)
        nn.init.kaiming_uniform_(self.A.weight, a=5 ** 0.5)
        nn.init.zeros_(self.B.weight)
        self.s = alpha / r

    def forward(self, x):
        return self.lin(x) + self.B(self.A(x)) * self.s


class Netz(nn.Module):
    def __init__(self, r):
        super().__init__()
        from transformers import AutoModel
        m = AutoModel.from_pretrained("facebook/dinov2-large", dtype=torch.bfloat16, attn_implementation="sdpa")
        m.encoder.layer = m.encoder.layer[:16]
        for p in m.parameters():
            p.requires_grad = False
        for L in m.encoder.layer:
            att = L.attention.attention
            att.query, att.value = LoRA(att.query, r), LoRA(att.value, r)
            for l_ in (att.query, att.value):              # LoRA-Gewichte in fp32, Basis bleibt bf16
                l_.A.float()
                l_.B.float()
        m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.m = m
        self.kopf = nn.Sequential(nn.LayerNorm(2048), nn.Dropout(0.1), nn.Linear(2048, 1))

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.m(pixel_values=x, output_hidden_states=True).hidden_states[16]
        f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float()
        return self.kopf(f).squeeze(1)


MU = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
SD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def norm(c):
    t = torch.from_numpy(c).cuda().permute(0, 3, 1, 2).float() / 255.0
    return ((t - MU.cuda()) / SD.cuda()).to(torch.bfloat16)


def ziehen(train, rng, bild_je_batch):
    je = collections.defaultdict(list)
    for t in train:
        je[(t[2], t[1])].append(t)
    gk = [g for g in KI_GEW if je[(g, 1)]]
    gm = [g for g in M_GEW if je[(g, 0)]]
    wk = np.array([KI_GEW[g] for g in gk]) / sum(KI_GEW[g] for g in gk)
    wm = np.array([M_GEW[g] for g in gm]) / sum(M_GEW[g] for g in gm)
    print(f"  KI-Gruppen {dict(zip(gk, wk.round(2)))}, Mensch-Gruppen {dict(zip(gm, wm.round(2)))}", flush=True)
    while True:
        b = []
        for k in range(bild_je_batch):
            if k % 2:
                g = gk[rng.choice(len(gk), p=wk)]
                b.append(random.choice(je[(g, 1)]))
            else:
                g = gm[rng.choice(len(gm), p=wm)]
                b.append(random.choice(je[(g, 0)]))
        yield b


def lader(train, bild_je_batch, crops, q, stop):
    rng = np.random.default_rng(0)
    random.seed(0)
    with ThreadPoolExecutor(10) as ex:
        for b in ziehen(train, rng, bild_je_batch):
            if stop.is_set():
                return
            cs = list(ex.map(laden_crops, b))
            X, Y = [], []
            for c, t in zip(cs, b):
                if c is None or not len(c):
                    continue
                for j in rng.choice(len(c), size=crops, replace=len(c) < crops):
                    x = c[j]
                    if rng.random() < 0.5:
                        x = x[:, ::-1]
                    X.append(x)
                    Y.append(t[1])
            q.put((np.ascontiguousarray(np.stack(X)), np.array(Y, np.float32)))


@torch.no_grad()
def bewerten(netz, test_crops):
    netz.eval()
    s = []
    for c in test_crops:
        s.append(float(netz(norm(c)).float().mean()) if c is not None else np.nan)
    netz.train()
    return np.array(s)


def auswertung(test, s, schritt, z_log):
    y, p8 = test["y"], test["p8"].clip(1e-6, 1 - 1e-6)
    zp = (np.log(p8 / (1 - p8)) - 3.67) / 2.64
    ok = ~np.isnan(s)
    zl = (s - np.nanmean(s)) / np.nanstd(s)
    zv = (test["v4"] - test["v4"].mean()) / test["v4"].std()
    kan = test["kanal"]
    gem = [c for c in set(kan) if len(set(y[kan == c])) == 2]
    alt = ~test["spaet"] & ok
    masken = (("alt", alt), ("alle", ok), ("alt_kanal", alt & np.isin(kan, gem)))
    zeile = {}
    for mn, m in masken:
        for vn, v in (("lora", zl), ("lora+p8", zl + 0.25 * zp), ("v4", zv), ("v4+p8", zv + 0.25 * zp),
                      ("lora+v4+p8", zl + zv + 0.25 * zp)):
            zeile[f"{mn}:{vn}"] = round(roc_auc_score(y[m], v[m]), 3)
    print(f"[{schritt}] " + "  ".join(f"{k} {v}" for k, v in zeile.items()), flush=True)
    z_log.append(dict(schritt=schritt, **zeile))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schritte", type=int, default=2500)
    ap.add_argument("--bilder", type=int, default=16)
    ap.add_argument("--crops", type=int, default=2)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ohne-dl", action="store_true")
    ap.add_argument("--paare", type=int, default=0, help="Wallhaven-Paare dazu (Anzahl Motive)")
    ap.add_argument("--name", default="a")
    a = ap.parse_args()
    os.makedirs(AUSG, exist_ok=True)
    torch.manual_seed(0)
    train, test = daten(a.ohne_dl, a.paare)
    print("Test-Ausschnitte laden ...", flush=True)
    with ThreadPoolExecutor(10) as ex:
        test_crops = list(ex.map(ausschnitte8, test["pfad"]))
    netz = Netz(a.r).cuda()
    lora = [p for nm, p in netz.named_parameters() if p.requires_grad and (".A." in nm or ".B." in nm)]
    kopf = list(netz.kopf.parameters())
    print(f"trainierbar: LoRA {sum(p.numel() for p in lora) / 1e6:.2f} M, Kopf {sum(p.numel() for p in kopf)}", flush=True)
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": kopf, "lr": a.lr * 10}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 10], total_steps=a.schritte,
                                                pct_start=0.05, anneal_strategy="cos")
    lossf = nn.BCEWithLogitsLoss()
    z_log = []
    auswertung(test, bewerten(netz, test_crops), 0, z_log)       # Schritt 0 = Zufallskopf (Kontrolle)
    q, stop = queue.Queue(maxsize=6), threading.Event()
    th = threading.Thread(target=lader, args=(train, a.bilder, a.crops, q, stop), daemon=True)
    th.start()
    t0, verl = time.time(), []
    for s in range(1, a.schritte + 1):
        X, Y = q.get()
        out = netz(norm(X))
        loss = lossf(out, torch.from_numpy(Y).cuda())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora + kopf, 1.0)
        opt.step()
        sched.step()
        verl.append(loss.item())
        if s % 100 == 0:
            print(f"  {s}/{a.schritte} loss {np.mean(verl[-100:]):.4f}  {(time.time() - t0) / 60:.1f} min  "
                  f"VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
        if s % 500 == 0 or s == a.schritte:
            s_letzt = bewerten(netz, test_crops)
            auswertung(test, s_letzt, s, z_log)
    stop.set()
    torch.save({k: v for k, v in netz.state_dict().items() if ".A." in k or ".B." in k or k.startswith("kopf.")},
               f"{AUSG}/lora_{a.name}.pt")
    json.dump(dict(args=vars(a), log=z_log), open(f"{AUSG}/lora_{a.name}.json", "w"), indent=1)
    # Einzelscores fuer Bootstrap/spaetere Testsaetze (02.12.)
    np.savez(f"{AUSG}/lora_{a.name}_scores.npz", pfad=np.array(test["pfad"]), lora=s_letzt, v4=test["v4"],
             p8=test["p8"], y=test["y"], spaet=test["spaet"], kanal=test["kanal"])
    print("FERTIG", flush=True)


if __name__ == "__main__":
    main()

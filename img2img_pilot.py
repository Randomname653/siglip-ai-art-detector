r"""img2img_pilot.py — (03.12.2026) Pilot: inhaltsgleiche img2img-Paare aus Band-Menschen ("ai-assisted repainting").

Frage: Sehen die jetzigen Modelle (v4-Kopf, LoRA a / paare, p8sx) die Generatorspur, wenn Inhalt, Komposition und
Strich gleich bleiben? Paar-AUC Original vs. Kopie ~0,5 -> blind, Paare bringen neue Information (dann 7.000 fuer
Training); ~0,95 -> sehen sie schon, wenig Nutzen.

Menschen = die Mensch-Klicks der unverzerrten Testsaetze (alt vor STICHTAG + Zufall), NICHT im Training von v4/LoRA.
(Fuer ein spaeteres Training kommen die Kopien dieser Bilder NIE ins Training — sie sind Testbilder.)
Modelle reihum: wai_illustrious, illustrious, noobai (v-pred), pony; Staerke gleichverteilt 0,35-0,65.
Prompt: WD14-EVA02-Tags (allgemein >= 0,35 + Figuren) des Originals mit Modell-Praefix, blockweise kodiert (encode_long).
Kopie: ~1 MP rechnen, auf Originalgroesse zurueck, Telegram-JPEG (<=1280, q87, 4:2:0). Jugendschutz: Original UND Kopie
durch wd_pruefen; Treffer werden nie gespeichert.

    python img2img_pilot.py --erzeugen [--n 500]
    python img2img_pilot.py --bewerten
"""
import argparse
import collections
import gc
import io
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HIER)
from pfade import DATASETS, PROJEKT                       # noqa: E402

# I2I_NATIV=1 (03.12.): Kopie in Originalgroesse rechnen (nur auf Vielfaches von 8 beschnitten), ohne Skalierung —
# prueft, ob der Pilot-Befund (Kopie > Original 0,99) nur an der Hochskalierung von ~1 MP lag.
NATIV = os.environ.get("I2I_NATIV") == "1"
AUS = f"{DATASETS}/img2img_pilot" + ("_nativ" if NATIV else "")
MANIFEST = f"{AUS}/manifest.jsonl"
MODELLE = ("wai_illustrious", "illustrious", "noobai", "pony")


def menschen():
    z = np.load(f"{DATASETS}/lora_test/mess_zufall_scores.npz")
    m = (z["y"] == 0) & (~z["spaet"] | z["zufall"])
    return [str(p) for p in z["pfad"][m]]


def tags(im):
    from imgutils.tagging import get_wd14_tags
    _, g, ch = get_wd14_tags(im, model_name="EVA02_Large", general_threshold=0.35, character_threshold=0.85)
    t = [k for k, _ in sorted(ch.items(), key=lambda e: -e[1])] + [k for k, _ in sorted(g.items(), key=lambda e: -e[1])]
    return ", ".join(x.replace("_", " ") for x in t)


def groesse(w, h, mp=1.0):
    ar = w / h
    hh = math.sqrt(mp * 1e6 / ar)
    r = lambda v: max(512, int(round(v / 64)) * 64)                # noqa: E731
    return r(hh * ar), r(hh)


INFO = f"{DATASETS}/img2img_pilot/originale.json"
HAUPT_PY = os.environ.get("I2I_HAUPT_PY", os.path.join(PROJEKT, ".venv", "Scripts", "python.exe"))  # hat imgutils (WD-Schutz)


def telegram_bytes(im):
    """wie neue_ki_quellen.telegram_bytes (hier kopiert: die Generator-venv hat imgutils nicht)."""
    w, h = im.size
    if max(w, h) > 1280:
        f = 1280 / max(w, h)
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=87, subsampling=2)
    return buf.getvalue()


def vorbereiten():
    """(Haupt-venv) Originale: WD-Schutz + Tags -> originale.json. Gesperrte Originale fallen raus."""
    from neue_ki_quellen import wd_pruefen
    os.makedirs(AUS, exist_ok=True)
    info, gesp = {}, 0
    for p in menschen():
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            continue
        gesperrt, rating = wd_pruefen(im)
        if gesperrt:
            gesp += 1
            continue
        info[p] = dict(tags=tags(im), rating=rating, w=im.size[0], h=im.size[1])
    json.dump(info, open(INFO, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"Originale frei {len(info)}, gesperrt {gesp} -> {INFO}", flush=True)


def wd_worker():
    """(Haupt-venv) liest [4 Byte Laenge][JPEG] von stdin, antwortet je Bild eine Zeile '1' (gesperrt) / '0'."""
    import struct
    aus = os.fdopen(os.dup(1), "w")                        # Antwortkanal; alles andere (Bibliotheks-Ausgaben) -> stderr
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from neue_ki_quellen import wd_pruefen
    ein = sys.stdin.buffer
    while True:
        k = ein.read(4)
        if len(k) < 4:
            return
        b = ein.read(struct.unpack("<I", k)[0])
        try:
            g = wd_pruefen(Image.open(io.BytesIO(b)).convert("RGB"))[0]
        except Exception:
            g = True                                       # im Zweifel sperren
        aus.write("1\n" if g else "0\n")
        aus.flush()


class WD:
    """(Generator-venv) Schutzpruefung im Speicher ueber den Worker-Prozess der Haupt-venv."""
    def __init__(self):
        self.p = None                                      # erst nach dem Modell-Laden starten (Speicherspitze)

    def starten(self):
        self.p = subprocess.Popen([HAUPT_PY, "-u", os.path.abspath(__file__), "--wd-worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, cwd=HIER, text=False)

    def gesperrt(self, b):
        import struct
        if self.p is None:
            self.starten()
        self.p.stdin.write(struct.pack("<I", len(b)) + b)
        self.p.stdin.flush()
        z = self.p.stdout.readline().strip()
        if z not in (b"0", b"1"):
            raise RuntimeError("WD-Worker antwortet nicht")
        return z == b"1"


def erzeugen(n):
    """(Generator-venv lab/dataset/.venv-gen)"""
    import torch
    sys.path.insert(0, os.path.join(PROJEKT, "lab", "dataset"))
    import generate as G
    from diffusers import StableDiffusionXLImg2ImgPipeline
    wd = WD()
    os.makedirs(AUS, exist_ok=True)
    fertig = set()
    if os.path.exists(MANIFEST):
        fertig = {(e["original"], e["modell"]) for e in map(json.loads, open(MANIFEST, encoding="utf-8"))}
    info = json.load(open(INFO, encoding="utf-8"))
    M = sorted(info)
    rng = np.random.default_rng(20261203)
    # Auftraege: jedes Original reihum mit verschiedenen Modellen, bis n erreicht
    auf = []
    k = 0
    while len(auf) < n:
        for p in M:
            if len(auf) >= n:
                break
            auf.append((p, MODELLE[k % len(MODELLE)], float(rng.uniform(0.35, 0.65)), int(rng.integers(1 << 31))))
            k += 1
        k += 1                                             # naechste Runde: anderes Modell je Original
    je = collections.defaultdict(list)
    for a in auf:
        if (a[0], a[1]) not in fertig:
            je[a[1]].append(a)
    print(f"{len(M)} Menschen, {len(auf)} Auftraege, offen {sum(map(len, je.values()))}", flush=True)
    log = open(MANIFEST, "a", encoding="utf-8")
    t0, z = time.time(), collections.Counter()
    for modell in MODELLE:
        if not je[modell]:
            continue
        cfg = G.MODELS[modell]
        # NICHT from_pipe: legt in diffusers 0.40 eine zweite Modellkopie an (+6,6 GB, Karte lief in den Shared-Speicher,
        # 12 s/Bild). Aus den Komponenten gebaut: 6,6 GB, Spitze 10,7 GB, 2,5 s/Bild (gemessen 03.12.).
        base = G.load_pipe(modell)
        pipe = StableDiffusionXLImg2ImgPipeline(**base.components)
        del base
        os.makedirs(f"{AUS}/{modell}", exist_ok=True)
        for p, _, st, seed in je[modell]:
            tg, rating, w, h = info[p]["tags"], info[p]["rating"], info[p]["w"], info[p]["h"]
            if NATIV:
                if w * h > 1.7e6:                          # z. B. 1440x2560: Karte laeuft ueber (40 GB shared)
                    z["zu_gross_nativ"] += 1               # -> weglassen statt skalieren (Skalierung ist ja die Frage)
                    continue
                gw, gh = w // 8 * 8, h // 8 * 8
                init = Image.open(p).convert("RGB").crop((0, 0, gw, gh))
            else:
                gw, gh = groesse(w, h)
                init = Image.open(p).convert("RGB").resize((gw, gh), Image.LANCZOS)
            gen = torch.Generator("cuda").manual_seed(seed)
            with torch.no_grad():                          # auch die Prompt-Kodierung (sonst haengt ein Autograd-Graph dran)
                pe, ne, pp, np_ = G.encode_long(pipe, "sdxl", [cfg["prefix"] + tg], [cfg["negative"]])
                out = pipe(image=init, strength=st, num_inference_steps=cfg["steps"], guidance_scale=cfg["cfg"],
                           prompt_embeds=pe, negative_prompt_embeds=ne, pooled_prompt_embeds=pp,
                           negative_pooled_prompt_embeds=np_, generator=gen).images[0]
            # Jede Bildgroesse legt eigene Puffer an; ohne Freigabe waechst der reservierte Speicher von Bild zu Bild
            # bis in den Shared-Speicher (03.12.: 22 GB + 11 GB shared, Faktor 50 langsamer).
            torch.cuda.empty_cache()
            if not NATIV:
                out = out.resize((w, h), Image.LANCZOS)
            b = telegram_bytes(out)
            if wd.gesperrt(b):                                   # nie speichern, nie zeigen
                z["kopie_gesperrt"] += 1
                continue
            ziel = f"{AUS}/{modell}/{os.path.splitext(os.path.basename(p))[0]}_s{int(st * 100)}.jpg"
            open(ziel, "wb").write(b)
            log.write(json.dumps(dict(original=p, kopie=ziel, modell=modell, staerke=round(st, 3), seed=seed,
                                      rating=rating, prompt=tg), ensure_ascii=False) + "\n")
            log.flush()
            z[modell] += 1
            if sum(z[m] for m in MODELLE) % 25 == 0:
                print(f"  {dict(z)}  {(time.time() - t0) / 60:.1f} min  reserviert "
                      f"{torch.cuda.memory_reserved() / 2**30:.1f} GB", flush=True)
        pipe = pe = ne = pp = np_ = out = init = None      # (nicht del: bei lauter uebersprungenen Bildern undefiniert)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  {modell} fertig, VRAM belegt {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    print(f"FERTIG {dict(z)} in {(time.time() - t0) / 60:.1f} min", flush=True)


def dino_merkmale(pfade):
    """DINOv2-16 + DINOv3-20 wie band_extra.rechnen (fuer den v4-Kopf)."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from transformers import AutoModel
    from nativ8 import K, ausschnitte8
    v2 = AutoModel.from_pretrained("facebook/dinov2-large", dtype=torch.float16).cuda().eval()
    v3 = AutoModel.from_pretrained("facebook/dinov3-vitl16-pretrain-lvd1689m", dtype=torch.bfloat16).cuda().eval()
    nreg = int(getattr(v3.config, "num_register_tokens", 0))
    im_m = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    im_s = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    o = (K - 384) // 2
    F = {"v2_16": np.zeros((len(pfade), 2048), np.float32), "v3_20": np.zeros((len(pfade), 2048), np.float32)}
    with ThreadPoolExecutor(8) as ex, torch.no_grad():
        for i, c in enumerate(ex.map(ausschnitte8, pfade)):
            if c is None:
                F["v2_16"][i] = F["v3_20"][i] = np.nan
                continue
            t =torch.from_numpy(c).cuda().permute(0, 3, 1, 2).float() / 255.0
            tc = t[:, :, o:o + 384, o:o + 384]
            hd = v2(pixel_values=((t - im_m) / im_s).half(), output_hidden_states=True).hidden_states[16].float()
            F["v2_16"][i] = torch.cat([hd[:, 0].mean(0), hd[:, 1:].mean((0, 1))]).cpu().numpy()
            h = v3(pixel_values=((tc - im_m) / im_s).to(torch.bfloat16), output_hidden_states=True).hidden_states[20].float()
            F["v3_20"][i] = torch.cat([h[:, 0].mean(0), h[:, 1 + nreg:].mean((0, 1))]).cpu().numpy()
    del v2, v3
    torch.cuda.empty_cache()
    return F


def p8sx(pfade):
    """p8sx-Logit per pruefe.py (Ordner mit Kopien unter eindeutigen Namen)."""
    ordner = f"{AUS}/_p8sx"
    if os.path.exists(ordner):
        shutil.rmtree(ordner)
    os.makedirs(ordner)
    namen = {}
    for i, p in enumerate(pfade):
        z = f"{ordner}/{i:05d}{os.path.splitext(p)[1].lower()}"
        shutil.copyfile(p, z)
        namen[os.path.basename(z)] = i
    subprocess.run([sys.executable, os.path.join(HIER, "pruefe.py"), ordner, "--kopf", "p8sx", "--aus", f"{AUS}/_p8sx_aus",
                    "--top", "0"], check=True, cwd=HIER)
    import csv
    s = np.full(len(pfade), np.nan)
    for r in csv.DictReader(open(f"{AUS}/_p8sx_aus/_p8sx.csv", encoding="utf-8-sig"), delimiter=";"):
        if r["ki_wahrscheinlichkeit"]:
            s[namen[os.path.basename(r["pfad"])]] = float(r["ki_wahrscheinlichkeit"])
    return s


def bewerten():
    import torch
    from sklearn.metrics import roc_auc_score
    import lora_test as LT
    from nativ8 import ausschnitte8
    E = [json.loads(z) for z in open(MANIFEST, encoding="utf-8")]
    orig = sorted({e["original"] for e in E})
    alle = orig + [e["kopie"] for e in E]
    io_ = {p: i for i, p in enumerate(alle)}
    print(f"{len(E)} Kopien von {len(orig)} Originalen", flush=True)
    _, test = LT.daten(ohne_dl=False, n_paare=0)          # nur fuer den v4-Kopf (gleiche Belege wie Produktion)
    S = {"v4": test["kopf"].score(dino_merkmale(alle))}
    crops = [ausschnitte8(p) for p in alle]
    for name in ("a", "paare"):
        netz = LT.Netz(16).cuda()
        netz.load_state_dict(torch.load(f"{LT.AUSG}/lora_{name}.pt", map_location="cuda"), strict=False)
        S[f"lora_{name}"] = LT.bewerten(netz, crops)
        del netz
        torch.cuda.empty_cache()
    S["p8sx"] = p8sx(alle)
    np.savez(f"{AUS}/scores.npz", pfad=np.array(alle), **S)
    zeilen = []
    for k, s in S.items():
        d = np.array([s[io_[e["kopie"]]] - s[io_[e["original"]]] for e in E])
        ok = ~np.isnan(d)
        # Paar-AUC = Anteil der Paare, in denen die Kopie hoeher liegt als ihr Original
        zeilen.append(f"{k:<11} Kopie>Original {np.mean(d[ok] > 0):.3f}   "
                      + "  ".join(f"{m}:{np.mean(d[ok & np.array([e['modell'] == m for e in E])] > 0):.2f}"
                                  for m in MODELLE)
                      + "   Staerke <0,45/0,45-0,55/>0,55: "
                      + "/".join(f"{np.mean(d[ok & b] > 0):.2f}" for b in (
                          np.array([e["staerke"] < 0.45 for e in E]),
                          np.array([0.45 <= e["staerke"] < 0.55 for e in E]),
                          np.array([e["staerke"] >= 0.55 for e in E]))))
        y = np.r_[np.zeros(len(orig)), np.ones(len(E))]
        sv = s[:len(alle)]
        m = ~np.isnan(sv)
        zeilen[-1] += f"   (ungepaart AUC {roc_auc_score(y[m], sv[m]):.3f})"
    print("\n" + "\n".join(zeilen), flush=True)
    open(f"{AUS}/ergebnis.txt", "w", encoding="utf-8").write("\n".join(zeilen) + "\n")
    print("FERTIG", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vorbereiten", action="store_true", help="Haupt-venv")
    ap.add_argument("--erzeugen", action="store_true", help="lab/dataset/.venv-gen")
    ap.add_argument("--wd-worker", action="store_true", help="intern")
    ap.add_argument("--bewerten", action="store_true", help="Haupt-venv")
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    if a.wd_worker:
        return wd_worker()
    if a.vorbereiten:
        vorbereiten()
    if a.erzeugen:
        erzeugen(a.n)
    if a.bewerten:
        bewerten()


if __name__ == "__main__":
    main()

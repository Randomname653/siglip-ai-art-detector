r"""zeitindex.py — (29.11.2026) Eigener Zeitindex: Taucht ein Band-Bild schon vor 08/2022 irgendwo auf?

Idee (Phase 3, Provenienz statt ML): Ein Bild, das in irgendeinem Telegram-Kanal vor 08/2022 gepostet wurde
(Datum im Dateinamen) oder vor 2022 auf Wallhaven lag (mtime auf dem NAS), kann nicht von heutigen Generatoren
stammen. Liegt ein Band-Bild als Pixel-Dublette eines solchen Bilds vor, hat es ein Alibi — ohne Danbooru.

Fingerabdruck wie ueberall im Labor: 32x32 Graustufen, mittelwertfrei, normiert; Treffer ab Kosinus 0,97.
Vorsicht: Bei 32 px kann auch eine img2img-Uebermalung eines alten Bilds treffen. Darum misst --abgleich
zuerst, wie oft belegte KI-Bilder (Danbooru-Beleg) ein falsches Alibi bekaemen — erst dann taugt es als Regel.

    python zeitindex.py --inventar     Bestand zaehlen (Telegram vor 08/2022, Wallhaven vor 2022)
    python zeitindex.py --daumen       Fingerabdruecke rechnen (fortsetzbar, gedrosselt)
    python zeitindex.py --abgleich     Band gegen Bestand, Bericht inkl. Fehl-Alibi-Rate auf belegter KI
"""
import argparse
import collections
import datetime as dt
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfade import DATASETS, NAS, PROJEKT         # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ORDNER = f"{DATASETS}/zeitindex"
KANAELE = os.path.join(PROJEKT, "Kanaele")
WALLHAVEN = f"{NAS}/wallpaper/wallhaven"     # seit der JXL-Umstellung (10/2026) dort, fast alles .jxl
DATUM_RE = re.compile(r"@(\d{2})-(\d{2})-(\d{4})_")
GRENZE_TG = (2022, 8, 1)
GRENZE_WH = dt.datetime(2022, 1, 1).timestamp()
ENDUNGEN = (".jpg", ".jpeg", ".png", ".webp", ".jxl")
SCHWELLE = 0.97
TEIL = 20000


def daumen(pfad):
    if pfad.lower().endswith(".jxl"):
        import pillow_jxl  # noqa: F401  (registriert JXL bei PIL)
    try:
        with Image.open(pfad) as im:
            if im.format == "JPEG":
                im.draft("L", (128, 128))          # JPEG-DCT-Skalierung: dekodiert nur ~1/8 der Pixel
            v = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), np.float32).ravel()
    except Exception:
        return None
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def bearbeitet(a, b):
    """True, wenn zwei 32-px-Dubletten bei 128 px lokal deutlich abweichen (Bearbeitung statt reiner Repost) oder
    eine Datei nicht lesbar ist. Kriterium: > 2 % der 8x8-Bloecke mit mittlerer z-Abweichung > 0,5 oder ein Block > 0,3
    (echte Dubletten 0,01-0,12; Varianten derselben Serie ~0,6; anderes Logo ~0,9)."""
    try:
        if a.lower().endswith(".jxl") or b.lower().endswith(".jxl"):
            import pillow_jxl  # noqa: F401
        bild = []
        for p in (a, b):
            with Image.open(p) as im:
                v = np.asarray(im.convert("L").resize((128, 128), Image.BILINEAR), np.float32)
            bild.append((v - v.mean()) / (v.std() + 1e-6))
    except Exception:
        return True
    blk = np.abs(bild[0] - bild[1]).reshape(16, 8, 16, 8).mean((1, 3))
    return bool((blk > 0.5).mean() > 0.02 or blk.max() > 0.3)     # 0,3: Varianten (#45, max 0,61) und Logo-Wechsel raus


def inventar():
    tg, n_tg = [], collections.Counter()
    for wurzel, dirs, dateien in os.walk(KANAELE):
        dirs[:] = [d for d in dirs if d != "_ai_quarantine"]
        for d in dateien:
            if not d.lower().endswith(ENDUNGEN) or "_thumb." in d.lower():
                continue
            m = DATUM_RE.search(d)
            if not m:
                n_tg["ohne Datum"] += 1
                continue
            t, mo, j = (int(x) for x in m.groups())
            if (j, mo, t) < GRENZE_TG:
                tg.append({"pfad": os.path.join(wurzel, d), "datum": f"{j:04d}-{mo:02d}-{t:02d}", "quelle": "telegram"})
                n_tg["vor 08/2022"] += 1
            else:
                n_tg["ab 08/2022"] += 1
    kan = collections.Counter(os.path.relpath(e["pfad"], KANAELE).split(os.sep)[0] for e in tg)
    print(f"Telegram: {dict(n_tg)}; vor 08/2022 in {len(kan)} Kanaelen", flush=True)
    for k, v in kan.most_common(10):
        print(f"   {v:7d}  {k[:50]}")
    wh = []
    for wurzel, _, dateien in os.walk(WALLHAVEN):
        for d in dateien:
            if d.lower().endswith(ENDUNGEN):
                p = os.path.join(wurzel, d)
                try:
                    mt = os.stat(p).st_mtime
                except OSError:
                    continue
                if mt < GRENZE_WH:
                    wh.append({"pfad": p, "datum": dt.datetime.fromtimestamp(mt).strftime("%Y-%m-%d"),
                               "quelle": "wallhaven"})
    print(f"Wallhaven vor 2022: {len(wh)}", flush=True)
    os.makedirs(ORDNER, exist_ok=True)
    json.dump(tg + wh, open(f"{ORDNER}/bestand.json", "w", encoding="utf-8"))
    print(f"Bestand gesamt {len(tg) + len(wh)} -> {ORDNER}/bestand.json", flush=True)


def inventar_wh(teil="anime"):
    """Wallhaven vor 2022 (mtime) als eigener Bestand; teil = anime / general / people / alle."""
    wurzel0 = WALLHAVEN if teil == "alle" else f"{WALLHAVEN}/{teil}"
    wh = []
    for wurzel, _, dateien in os.walk(wurzel0):
        for d in dateien:
            if d.lower().endswith(ENDUNGEN):
                p = os.path.join(wurzel, d)
                try:
                    mt = os.stat(p).st_mtime
                except OSError:
                    continue
                if mt < GRENZE_WH:
                    wh.append({"pfad": p, "datum": dt.datetime.fromtimestamp(mt).strftime("%Y-%m-%d"),
                               "quelle": f"wallhaven_{teil}"})
    json.dump(wh, open(f"{ORDNER}/bestand_wh.json", "w", encoding="utf-8"))
    print(f"Wallhaven {teil} vor 2022: {len(wh)} -> {ORDNER}/bestand_wh.json", flush=True)


def daumen_rechnen(name, pfade, threads=6):
    for t0 in range(0, len(pfade), TEIL):
        ziel = f"{ORDNER}/{name}_{t0 // TEIL:04d}.npy"
        if os.path.exists(ziel):
            continue
        with ThreadPoolExecutor(threads) as ex:
            vs = list(ex.map(daumen, pfade[t0:t0 + TEIL]))
        X = np.stack([v if v is not None else np.zeros(1024, np.float32) for v in vs]).astype(np.float16)
        np.save(ziel + ".tmp.npy", X)
        os.replace(ziel + ".tmp.npy", ziel)
        print(f"  {name}: {min(t0 + TEIL, len(pfade))}/{len(pfade)}", flush=True)


def laden(name, n):
    teile = [np.load(f"{ORDNER}/{name}_{i:04d}.npy") for i in range((n + TEIL - 1) // TEIL)]
    return np.concatenate(teile)


def band():
    return json.load(open(f"{DATASETS}/band_merkmale/pfade.json", encoding="utf-8"))


def abgleich():
    from bandquellen import ZIEL
    B = band()
    S = json.load(open(f"{ORDNER}/bestand.json", encoding="utf-8"))
    XB = laden("band", len(B)).astype(np.float32)
    XS = laden("bestand", len(S)).astype(np.float32)
    if os.path.exists(f"{ORDNER}/bestand_wh.json"):
        W = json.load(open(f"{ORDNER}/bestand_wh.json", encoding="utf-8"))
        try:
            XW = laden("wallhaven", len(W)).astype(np.float32)
            S, XS = S + W, np.concatenate([XS, XW])
        except FileNotFoundError:
            print("Wallhaven-Fingerabdruecke noch unvollstaendig -> ohne Wallhaven", flush=True)
    okB, okS = np.abs(XB).sum(1) > 0, np.abs(XS).sum(1) > 0
    print(f"Band {int(okB.sum())}/{len(B)}, Bestand {int(okS.sum())}/{len(S)} mit Fingerabdruck", flush=True)
    bester = np.full(len(B), -1.0, np.float32)
    wer = np.full(len(B), -1, np.int64)
    XSo = XS[okS]
    io = np.flatnonzero(okS)
    for a in range(0, len(XSo), 50000):
        C = XB @ XSo[a:a + 50000].T
        j = C.argmax(1)
        c = C[np.arange(len(XB)), j]
        neu = c > bester
        bester[neu], wer[neu] = c[neu], io[a + j[neu]]
    treffer = okB & (bester >= SCHWELLE)
    # Gegenprobe auf Belegen: belegte KI darf (fast) nie ein Alibi bekommen
    belege = {}
    for z in open(ZIEL, encoding="utf-8"):
        e = json.loads(z)
        if e.get("datei") and not e.get("grund"):
            belege[e["datei"].lower()] = e["label"]
    lab = np.array([belege.get(e["pfad"].lower(), -1) for e in B])
    print(f"\nBand-Bilder mit Alibi (Kosinus >= {SCHWELLE}): {int(treffer.sum())} von {int(okB.sum())}")
    print(f"  davon belegte Menschen: {int((treffer & (lab == 0)).sum())} von {int((lab == 0).sum())}"
          f"   | belegte KI (= FALSCHES Alibi): {int((treffer & (lab == 1)).sum())} von {int((lab == 1).sum())}")
    print(f"  Quelle der Treffer: {dict(collections.Counter(S[w]['quelle'] for w in wer[treffer]))}")
    for s in (0.95, 0.97, 0.98, 0.99):
        t = okB & (bester >= s)
        print(f"  Schwelle {s}: Alibi {int(t.sum())}, belegte M {int((t & (lab == 0)).sum())}, belegte KI {int((t & (lab == 1)).sum())}")
    out = [{"pfad": B[i]["pfad"], "kosinus": float(bester[i]), "alibi_pfad": S[wer[i]]["pfad"],
            "alibi_datum": S[wer[i]]["datum"], "alibi_quelle": S[wer[i]]["quelle"], "beleg": int(lab[i])}
           for i in np.flatnonzero(okB & (bester >= 0.95))]
    # Feinpruefung (30.11., User-Fund): 32 px uebersieht Bearbeitungen (z. B. geaenderte Kleidung). Paare mit lokal
    # deutlich abweichenden Bereichen bei 128 px gelten als "bearbeitet" -> kein Alibi (koennte eine KI-Uebermalung
    # eines alten Bilds sein). Auf dem ersten Lauf: 21 von 396 Alibis.
    with ThreadPoolExecutor(8) as ex:
        flags = list(ex.map(lambda o: bearbeitet(o["pfad"], o["alibi_pfad"]), out))
    for o, f in zip(out, flags):
        o["bearbeitet"] = f
    print(f"  davon bearbeitet (Feinpruefung 128 px): {sum(flags)}")
    json.dump(out, open(f"{ORDNER}/treffer.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"-> {ORDNER}/treffer.json ({len(out)} ab 0,95, zur Sichtpruefung)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventar", action="store_true")
    ap.add_argument("--daumen", action="store_true")
    ap.add_argument("--abgleich", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--wallhaven", metavar="TEIL", help="anime/general/people/alle: Wallhaven-Bestand + Fingerabdruecke")
    a = ap.parse_args()
    os.makedirs(ORDNER, exist_ok=True)
    if a.inventar:
        inventar()
    if a.daumen:
        daumen_rechnen("band", [e["pfad"] for e in band()], a.threads)
        daumen_rechnen("bestand", [e["pfad"] for e in json.load(open(f"{ORDNER}/bestand.json", encoding="utf-8"))],
                       a.threads)
        print("DAUMEN FERTIG", flush=True)
    if a.wallhaven:
        if not os.path.exists(f"{ORDNER}/bestand_wh.json"):
            inventar_wh(a.wallhaven)
        daumen_rechnen("wallhaven", [e["pfad"] for e in json.load(open(f"{ORDNER}/bestand_wh.json", encoding="utf-8"))],
                       a.threads)
        print("WALLHAVEN FERTIG", flush=True)
    if a.abgleich:
        abgleich()


if __name__ == "__main__":
    main()

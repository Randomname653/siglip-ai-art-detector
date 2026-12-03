r"""ki_dubletten.py — (30.11.2026) Gegenstueck zum Zeit-Alibi: Band-Bilder, die Pixel-Dubletten bestaetigter KI sind.

KI-Bestand: alle Dateien in Kanaele\_ai_quarantine, je nach juengster review_log-Entscheidung in Stufen:
  bestaetigt   ai_confirmed (vom User im Review als KI bestaetigt)
  quelle       auto_quar_quelle (KI-Beleg aus der Quellensuche, z. B. Danbooru ai-generated)
  def_ai       auto_quar_def_ai (Generator-Metadaten, Kanal-KI-Tag oder p8sx >= 0.9999)
  high         auto_quar_high (Altlauf mit XGB-Meta, am wenigsten verlaesslich)
Fingerabdruck wie zeitindex.py (32x32, Kosinus >= 0,97). Band-Fingerabdruecke kommen aus <DATASETS>/zeitindex.

Gegenprobe: Kein belegter Mensch (Danbooru-Beleg im Band-Manifest, Zeit-Alibi oder User-Klick "kept_as_human")
darf einen KI-Treffer bekommen. Ergebnis: <DATASETS>/zeitindex/ki_treffer.json

    python ki_dubletten.py
"""
import collections
import json
import os
import sqlite3
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bandquellen import ZIEL                     # noqa: E402
from pfade import PROJEKT                        # noqa: E402
from pfade import PROJEKT                        # noqa: E402
from zeitindex import ORDNER, TEIL, band, daumen_rechnen, laden   # noqa: E402

QUAR = os.path.join(PROJEKT, "Kanaele", "_ai_quarantine")
DB = os.path.join(PROJEKT, "features.db")
STUFEN = {"ai_confirmed": "bestaetigt", "auto_quar_quelle": "quelle", "auto_quar_def_ai": "def_ai",
          "auto_quar_high": "high"}
SCHWELLE = 0.97


def n(p):
    return os.path.normcase(os.path.normpath(p))


def main():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute("SELECT ts, decision, path FROM review_log ORDER BY id").fetchall()
    c.close()
    # Nur echte Klicks sind Labels (wie tg_labels.klicks): juengste Entscheidung je Bild, Eintraege < 0,5 s nach dem
    # vorigen verworfen (Massen-/Auto-Eintraege, z. B. das alte Modell-Ensemble und der 06.09.-Bulk). Auto-Quarantaene
    # (auto_quar_*) bleibt eigene Stufe; ein auto-Eintrag ist nie "bestaetigt".
    import datetime as dt
    stufe, klick, prev = {}, {}, None
    for ts, d, p in rows:
        x = dt.datetime.fromisoformat(ts)
        gap = (x - prev).total_seconds() if prev else 99.0
        prev = x
        q = n(p)
        if d in ("ai_confirmed", "kept_as_human"):
            klick[q] = None if gap < 0.5 else d
        elif d in ("skipped", "kept_ai", "neu_bewerten", "muell"):
            klick.pop(q, None)
        if d in STUFEN and d != "ai_confirmed":
            stufe[q] = STUFEN[d]
    for q, d in klick.items():
        if d == "ai_confirmed":
            stufe[q] = "bestaetigt"
    mensch = {q for q, d in klick.items() if d == "kept_as_human"}
    ki = sorted(os.path.join(QUAR, f) for f in os.listdir(QUAR)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    st = [stufe.get(n(p), "unbekannt") for p in ki]
    print(f"KI-Bestand {len(ki)}: {dict(collections.Counter(st))}", flush=True)
    liste = f"{ORDNER}/ki_bestand.json"
    if not os.path.exists(liste):
        json.dump([{"pfad": p, "stufe": s} for p, s in zip(ki, st)], open(liste, "w", encoding="utf-8"), ensure_ascii=False)
    K = json.load(open(liste, encoding="utf-8"))
    for e in K:                                   # Stufe immer frisch aus review_log (die Liste speichert nur Pfade)
        e["stufe"] = stufe.get(n(e["pfad"]), "unbekannt")
    print(f"Stufen (nur echte Klicks als 'bestaetigt'): {dict(collections.Counter(e['stufe'] for e in K))}", flush=True)
    daumen_rechnen("ki", [e["pfad"] for e in K], threads=6)
    XK = laden("ki", len(K)).astype(np.float32)
    B = band()
    XB = laden("band", len(B)).astype(np.float32)
    okB, okK = np.abs(XB).sum(1) > 0, np.abs(XK).sum(1) > 0
    best = np.full(len(B), -1.0, np.float32)
    wer = np.full(len(B), -1, np.int64)
    io = np.flatnonzero(okK)
    for a in range(0, len(io), 40000):
        C = XB @ XK[io[a:a + 40000]].T
        j = C.argmax(1)
        cc = C[np.arange(len(XB)), j]
        neu = cc > best
        best[neu], wer[neu] = cc[neu], io[a + j[neu]]
    # Gegenprobe: belegte Menschen
    beleg = {}
    for z in open(ZIEL, encoding="utf-8"):
        e = json.loads(z)
        if e.get("datei") and not e.get("grund"):
            beleg[n(e["datei"])] = e["label"]
    try:
        zeit = {n(e["pfad"]) for e in json.load(open(os.path.join(PROJEKT, "zeit_alibi.json"), encoding="utf-8"))}
    except OSError:
        zeit = set()
    bp = [n(e["pfad"]) for e in B]
    ist_mensch = np.array([beleg.get(p) == 0 or p in zeit or p in mensch for p in bp])
    ist_ki = np.array([beleg.get(p) == 1 for p in bp])
    print(f"\nBand {int(okB.sum())} Bilder; davon belegte Menschen {int(ist_mensch.sum())}, belegte KI {int(ist_ki.sum())}")
    print(f"{'Schwelle':<9} {'Treffer':>8}  {'je Stufe des KI-Gegenstuecks':<55} {'FALSCH (Mensch)':>15} {'belegte KI':>10}")
    for s in (0.95, 0.97, 0.98, 0.99):
        t = okB & (best >= s)
        ks = collections.Counter(K[w]["stufe"] for w in wer[t])
        print(f"{s:<9} {int(t.sum()):8d}  {str(dict(ks)):<55} {int((t & ist_mensch).sum()):15d} {int((t & ist_ki).sum()):10d}")
    t = okB & (best >= 0.95)
    out = [{"pfad": B[i]["pfad"], "kosinus": float(best[i]), "ki_pfad": K[wer[i]]["pfad"], "stufe": K[wer[i]]["stufe"],
            "mensch_beleg": bool(ist_mensch[i]), "ki_beleg": bool(ist_ki[i])} for i in np.flatnonzero(t)]
    json.dump(out, open(f"{ORDNER}/ki_treffer.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"-> {ORDNER}/ki_treffer.json ({len(out)} ab 0,95)")


if __name__ == "__main__":
    main()

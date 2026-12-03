r"""alibi_erbe.py — (30.11.2026) Mensch-Alibis an Pixel-Dubletten vererben (User-Wunsch).

Hat eine Kopie eines Bilds ein belegtes Mensch-Alibi, gilt es fuer alle pixelgleichen Kopien in anderen Kanaelen.
Quellen des Alibis:
  quelle   quelle_urteil in QUELLE_MENSCH_ALIBI (datiertes Original, Kuenstler-/Handle-/Zwei-Quellen-Alibi)
  zeit     zeit_alibi.json (Post vor 08/2022 irgendwo)
  klick    echter Review-Klick "kept_as_human" (wie tg_labels.klicks: < 0,5 s nach dem vorigen Eintrag verworfen)
Ziele: alle offenen Band-Bilder (band_merkmale/pfade.json) und alle Dateien in _ai_quarantine.
Treffer: 32-px-Kosinus >= 0,97 UND Feinpruefung 128 px (keine Bearbeitung, zeitindex.bearbeitet).
Gegenprobe: Ziele mit Danbooru-KI-Beleg oder echtem KI-Klick duerfen kein Alibi erben (wird gezaehlt und verworfen).

Ausgabe:
  <DATASETS>/zeitindex/erbe_band.json        -> wird mit --schreiben in <PROJEKT>/zeit_alibi.json gemischt
  <DATASETS>/zeitindex/erbe_quarantaene.json  Quarantaene-Kopien mit Mensch-Alibi (Kandidaten zum Zuruecklegen)

    python alibi_erbe.py [--schreiben]
"""
import argparse
import collections
import datetime as dt
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bandquellen import ZIEL                     # noqa: E402
from pfade import PROJEKT                        # noqa: E402
from zeitindex import ORDNER, band, bearbeitet, daumen_rechnen, laden   # noqa: E402

sys.path.insert(0, PROJEKT)
ZEIT = os.path.join(PROJEKT, "zeit_alibi.json")
SCHWELLE = 0.97


def n(p):
    return os.path.normcase(os.path.normpath(p))


def quellen_alibis(I):
    c = sqlite3.connect(f"file:{I.CACHE_DB_PATH}?mode=ro", uri=True)
    roh = collections.defaultdict(list)
    for tab in ("iqdb_lookup", "source_lookup"):
        for p, js in c.execute(f"SELECT path, results_json FROM {tab}"):
            try:
                roh[p].extend(json.loads(js))
            except ValueError:
                pass
    rows = c.execute("SELECT ts, decision, path FROM review_log ORDER BY id").fetchall()
    c.close()
    out = {}
    for p, tr in roh.items():
        if "_ai_quarantine" in p or not os.path.exists(p):
            continue
        kurz, text = I.quelle_urteil(tr)
        if kurz in I.QUELLE_MENSCH_ALIBI:
            out[n(p)] = (p, f"Quellen-Alibi: {text}")
    for e in json.load(open(ZEIT, encoding="utf-8")):
        if os.path.exists(e["pfad"]):
            out.setdefault(n(e["pfad"]), (e["pfad"], f"Zeit-Alibi: {e['alibi_datum']}"))
    klick, prev = {}, None
    for ts, d, p in rows:
        x = dt.datetime.fromisoformat(ts)
        gap = (x - prev).total_seconds() if prev else 99.0
        prev = x
        if d in ("ai_confirmed", "kept_as_human"):
            klick[n(p)] = (p, None if gap < 0.5 else d)
        elif d in ("skipped", "kept_ai", "neu_bewerten", "muell"):
            klick.pop(n(p), None)
    ki_klick = {q for q, (p, d) in klick.items() if d == "ai_confirmed"}
    for q, (p, d) in klick.items():
        if d == "kept_as_human" and "_ai_quarantine" not in p and os.path.exists(p):
            out.setdefault(q, (p, "Review-Klick: Mensch"))
    return out, ki_klick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schreiben", action="store_true", help="Band-Erbe in zeit_alibi.json mischen (Backup vorher)")
    a = ap.parse_args()
    import imagesort as I
    src, ki_klick = quellen_alibis(I)
    S = sorted(src.values())
    print(f"Alibi-Quellen: {len(S)} ({dict(collections.Counter(t.split(':')[0] for _, t in S))})", flush=True)
    json.dump([p for p, _ in S], open(f"{ORDNER}/erbe_quellen.json", "w", encoding="utf-8"), ensure_ascii=False)
    for f in [f for f in os.listdir(ORDNER) if f.startswith("erbe_q_")]:
        os.remove(os.path.join(ORDNER, f))         # Quellenliste aendert sich je Lauf -> Fingerabdruecke neu
    daumen_rechnen("erbe_q", [p for p, _ in S], threads=6)
    XS = laden("erbe_q", len(S)).astype(np.float32)
    B = band()
    K = json.load(open(f"{ORDNER}/ki_bestand.json", encoding="utf-8"))
    ziele = {"band": ([e["pfad"] for e in B], laden("band", len(B)).astype(np.float32)),
             "quarantaene": ([e["pfad"] for e in K], laden("ki", len(K)).astype(np.float32))}
    ki_beleg = set()
    for z in open(ZIEL, encoding="utf-8"):
        e = json.loads(z)
        if e.get("datei") and not e.get("grund") and e["label"] == 1:
            ki_beleg.add(n(e["datei"]))
    okS = np.abs(XS).sum(1) > 0
    for name, (pf, XT) in ziele.items():
        best = np.full(len(pf), -1.0, np.float32)
        wer = np.full(len(pf), -1, np.int64)
        io = np.flatnonzero(okS)
        for s0 in range(0, len(io), 20000):
            C = XT @ XS[io[s0:s0 + 20000]].T
            j = C.argmax(1)
            cc = C[np.arange(len(XT)), j]
            neu = cc > best
            best[neu], wer[neu] = cc[neu], io[s0 + j[neu]]
        kand = [i for i in np.flatnonzero((np.abs(XT).sum(1) > 0) & (best >= SCHWELLE))
                if n(pf[i]) != n(S[wer[i]][0])]
        with ThreadPoolExecutor(8) as ex:
            flags = list(ex.map(lambda i: bearbeitet(pf[i], S[wer[i]][0]), kand))
        echt = [i for i, f in zip(kand, flags) if not f]
        konflikt = [i for i in echt if n(pf[i]) in ki_beleg or n(pf[i]) in ki_klick]
        gut = [i for i in echt if i not in set(konflikt)]
        print(f"{name}: Kandidaten {len(kand)}, bearbeitet {sum(flags)}, Konflikt mit KI-Beleg/-Klick {len(konflikt)}, "
              f"erben Alibi {len(gut)} ({dict(collections.Counter(S[wer[i]][1].split(':')[0] for i in gut))})", flush=True)
        out = [{"pfad": pf[i], "alibi_pfad": S[wer[i]][0], "alibi_datum": S[wer[i]][1][:160],
                "kosinus": round(float(best[i]), 4), "art": "erbe"} for i in gut]
        json.dump(out, open(f"{ORDNER}/erbe_{name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        json.dump([{"pfad": pf[i], "alibi_pfad": S[wer[i]][0]} for i in konflikt],
                  open(f"{ORDNER}/erbe_{name}_konflikt.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if a.schreiben:
        import shutil
        import time
        shutil.copy(ZEIT, os.path.join(PROJEKT, "backups", f"zeit_alibi_{time.strftime('%Y-%m-%d_%H%M')}_vor_erbe.json"))
        Z = [e for e in json.load(open(ZEIT, encoding="utf-8")) if e.get("art") != "erbe"]
        da = {n(e["pfad"]) for e in Z}
        neu = [e for e in json.load(open(f"{ORDNER}/erbe_band.json", encoding="utf-8")) if n(e["pfad"]) not in da]
        json.dump(Z + neu, open(ZEIT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"zeit_alibi.json: {len(Z)} + {len(neu)} geerbte = {len(Z) + len(neu)}")


if __name__ == "__main__":
    main()

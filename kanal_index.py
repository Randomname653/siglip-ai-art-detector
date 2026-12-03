r"""kanal_index.py — (01.12.2026) Ein lokaler Durchlauf ueber alle Kanal-Bilder ab 08/2022 (+ ohne Datum).

Je Bild in einem Lesevorgang:
  - 32-px-Fingerabdruck wie zeitindex.daumen (Satz "neu" in <DATASETS>/zeitindex) -> Abgleich gegen lokale
    KI-Datensaetze (AIBooru, CivitAI, ...) ohne jede Netzabfrage
  - XMP aus dem Telegram-Export: dc:source-Links (Pixiv, X/Twitter, Danbooru, yande.re, ...), Beitragstext, Tags
    -> Quellen-Links ohne Bildsuche (Stichprobe 01.12.: 16 % der Dateien haben einen Quell-Link)
Quarantaene (eigener Satz "ki") und Posts vor 08/2022 (Satz "bestand") haben schon Fingerabdruecke.

Ausgabe: <DATASETS>/zeitindex/neu.json (Pfadliste), neu_XXXX.npy (float16), neu_xmp_XXXX.jsonl (nur Bilder mit XMP).
Fortsetzbar je Teil (20.000 Bilder).

    python kanal_index.py            Inventar (falls noch nicht da) + Durchlauf
    python kanal_index.py --bericht  Quell-Hosts und Link-Zahlen
"""
import argparse
import collections
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeitindex import DATUM_RE, ENDUNGEN, GRENZE_TG, KANAELE, ORDNER, TEIL, daumen   # noqa: E402

LISTE = f"{ORDNER}/neu.json"
_SRC = re.compile(rb"<dc:source>(.*?)</dc:source>", re.S)
_DESC = re.compile(rb"<dc:description>(.*?)</dc:description>", re.S)
_LI = re.compile(rb"<rdf:li[^>]*>(.*?)</rdf:li>", re.S)
_TAGS = re.compile(rb"<(dc:subject|digiKam:TagsList)>(.*?)</\1>", re.S)


def inventar():
    out, z = [], collections.Counter()
    for wurzel, dirs, dateien in os.walk(KANAELE):
        dirs[:] = [d for d in dirs if d != "_ai_quarantine"]
        for d in dateien:
            if not d.lower().endswith(ENDUNGEN) or "_thumb." in d.lower():
                continue
            m = DATUM_RE.search(d)
            if m:
                t, mo, j = (int(x) for x in m.groups())
                if (j, mo, t) < GRENZE_TG:
                    z["vor 08/2022 (schon im Bestand)"] += 1
                    continue
            z["ab 08/2022" if m else "ohne Datum"] += 1
            out.append(os.path.join(wurzel, d))
    out.sort()
    json.dump(out, open(LISTE, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"Inventar: {dict(z)} -> {len(out)} Bilder", flush=True)
    return out


def xmp(pfad):
    try:
        with open(pfad, "rb") as fh:
            roh = fh.read(65536)
    except OSError:
        return None
    a = roh.find(b"<x:xmpmeta")
    if a < 0:
        return None
    t = lambda b: b.decode("utf-8", "replace").strip()           # noqa: E731
    urls = []
    for s in _SRC.findall(roh):
        for u in re.findall(r"https?://[^\s<>\"']+", t(s)):
            u = u.replace("&amp;", "&")
            if u not in urls:
                urls.append(u)
    desc = " ".join(t(s) for s in _DESC.findall(roh))[:600]
    tags = sorted({t(li) for _, blk in _TAGS.findall(roh) for li in _LI.findall(blk)})
    if not (urls or desc or tags):
        return None
    return dict(urls=urls, text=desc, tags=tags[:40])


def eins(p):
    return daumen(p), xmp(p)


def lauf(L, threads):
    for t0 in range(0, len(L), TEIL):
        nr = t0 // TEIL
        ziel = f"{ORDNER}/neu_{nr:04d}.npy"
        if os.path.exists(ziel):
            continue
        teil = L[t0:t0 + TEIL]
        with ThreadPoolExecutor(threads) as ex:
            res = list(ex.map(eins, teil))
        with open(f"{ORDNER}/neu_xmp_{nr:04d}.jsonl", "w", encoding="utf-8") as fh:
            for p, (_, x) in zip(teil, res):
                if x:
                    fh.write(json.dumps(dict(pfad=p, **x), ensure_ascii=False) + "\n")
        X = np.stack([v if v is not None else np.zeros(1024, np.float32) for v, _ in res]).astype(np.float16)
        np.save(ziel + ".tmp.npy", X)
        os.replace(ziel + ".tmp.npy", ziel)
        print(f"  {min(t0 + TEIL, len(L))}/{len(L)}  (XMP {sum(1 for _, x in res if x)}, "
              f"Links {sum(1 for _, x in res if x and x['urls'])})", flush=True)
    print("FERTIG", flush=True)


def bericht():
    import glob
    hosts, n, mit = collections.Counter(), 0, 0
    for f in glob.glob(f"{ORDNER}/neu_xmp_*.jsonl"):
        for z in open(f, encoding="utf-8"):
            e = json.loads(z)
            n += 1
            mit += bool(e["urls"])
            for u in e["urls"]:
                h = re.sub(r"^https?://(www\.)?", "", u).split("/")[0].lower()
                hosts[h] += 1
    print(f"Bilder mit XMP {n}, mit Quell-Link {mit}")
    for h, v in hosts.most_common(25):
        print(f"  {v:8d}  {h}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bericht", action="store_true")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    if a.bericht:
        return bericht()
    L = json.load(open(LISTE, encoding="utf-8")) if os.path.exists(LISTE) else inventar()
    lauf(L, a.threads)


if __name__ == "__main__":
    main()

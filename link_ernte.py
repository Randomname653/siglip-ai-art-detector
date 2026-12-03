r"""link_ernte.py — (01.12.2026) Belege aus den Quell-Links der Telegram-Exporte (XMP dc:source, kanal_index.py).

269.877 Kanal-Bilder (ab 08/2022 + ohne Datum) tragen einen Quell-Link. Je Link ein Urteil, ohne Bildsuche:
  offline   Twitter/X- und Bluesky-Post-IDs (Zeitstempel in der ID, imagesort._quelle_offline),
            i.pximg.net-Pfade (Upload-Datum im Pfad)
  danbooru  Post-IDs gebuendelt (100 je Abfrage): ai-generated/ai-assisted -> KI, Upload vor 08/2022 -> Mensch
  andere    e621, Gelbooru, yande.re, DeviantArt, ... ueber imagesort.quelle_url_info (dauerhaft gecacht)
  pixiv     Werk-IDs ueber imagesort.pixiv_werk_info (1 Abfrage/s, gecacht): aiType 2 -> KI, Werk vor 08/2022
            -> Mensch, aiType 1 -> mensch_schwach (Selbstauskunft "nicht KI")
Urteil je Bild: ki / mensch / mensch_schwach; Bilder mit KI- UND Mensch-Link fliegen raus.
WD-Schutz erst bei der Uebernahme ins Training (band_extra.py) — Treffer werden nie gezeigt.

    python link_ernte.py --schnell     offline + Danbooru + andere Seiten  -> links_schnell.jsonl
    python link_ernte.py --pixiv       Pixiv-IDs (lang, fortsetzbar)       -> links_pixiv.jsonl
    python link_ernte.py --bericht
"""
import argparse
import collections
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfade import DATASETS, PROJEKT              # noqa: E402

sys.path.insert(0, PROJEKT)
XMP = f"{DATASETS}/zeitindex/neu_xmp_*.jsonl"
AUS = f"{DATASETS}/ki_belege"
GRENZE = "2022-08-01"
_DAN = re.compile(r"danbooru\.donmai\.us/posts/(\d+)")
_PXIMG = re.compile(r"pximg\.net/.*?/img/(\d{4})/(\d{2})/(\d{2})/\d{2}/\d{2}/\d{2}/(\d+)_")
_ANDERE = re.compile(r"(e621\.net|e926\.net|gelbooru\.com|yande\.re|konachan\.|zerochan\.net|deviantart\.com)")


def bilder():
    for f in sorted(glob.glob(XMP)):
        for z in open(f, encoding="utf-8"):
            e = json.loads(z)
            if e["urls"]:
                yield e["pfad"], e["urls"]


def urteil_datum(datum, ki):
    if ki == "ai" or ki == "mixed":
        return "ki"
    if datum and datum < GRENZE:
        return "mensch"
    return None


def schnell(I):
    os.makedirs(AUS, exist_ok=True)
    B = list(bilder())
    print(f"Bilder mit Quell-Link: {len(B)}", flush=True)
    z = collections.Counter()
    erg = collections.defaultdict(list)            # pfad -> [(dienst, urteil, datum)]
    dan = collections.defaultdict(list)            # post-id -> [pfad]
    andere = collections.defaultdict(list)
    for p, urls in B:
        for u in urls:
            o = I._quelle_offline(u)
            if o:
                u_ = urteil_datum(o.get("datum"), None)
                z[f"offline_{o['site']}_{u_}"] += 1
                if u_:
                    erg[p].append((o["site"].lower(), u_, o.get("datum")))
                continue
            m = _PXIMG.search(u)
            if m:
                d = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
                u_ = urteil_datum(d, None)
                z[f"pximg_{u_}"] += 1
                if u_:
                    erg[p].append(("pximg", u_, d))
                continue
            m = _DAN.search(u)
            if m:
                dan[int(m.group(1))].append(p)
                continue
            if _ANDERE.search(u):
                andere[u].append(p)
    print(f"offline: {dict(z)}", flush=True)
    print(f"Danbooru-Posts: {len(dan)}, andere Links: {len(andere)}", flush=True)
    ids = sorted(dan)
    for a in range(0, len(ids), 100):
        if I.DANBOORU_BLOCKIERT:
            print("STOP Danbooru: Cloudflare-Pruefung", flush=True)
            break
        teil = ids[a:a + 100]
        posts = None
        for versuch in range(3):
            posts = I._danbooru_json("/posts.json", tags="id:" + ",".join(map(str, teil)), limit=100)
            if posts is not None:
                break
            time.sleep(10)
        if posts is None:
            z["danbooru_fehler"] += len(teil)
            continue
        for d in posts:
            tags = set((d.get("tag_string_meta") or d.get("tag_string") or "").split()) | \
                set((d.get("tag_string") or "").split())
            ki = "ai" if "ai-generated" in tags else ("mixed" if "ai-assisted" in tags else None)
            datum = (d.get("created_at") or "")[:10] or None
            u_ = urteil_datum(datum, ki)
            z[f"danbooru_{u_}"] += 1
            if u_:
                for p in dan.get(int(d["id"]), []):
                    erg[p].append(("danbooru", u_, datum))
        if (a // 100) % 20 == 0:
            print(f"  Danbooru {a + len(teil)}/{len(ids)}  {dict(z)}", flush=True)
        time.sleep(1.0)
    for n, (u, ps) in enumerate(andere.items(), 1):
        info = I.quelle_url_info(u)
        if not info or info.get("status") == "fehlt":
            z["andere_ohne"] += 1
            continue
        u_ = urteil_datum(info.get("datum"), info.get("ki"))
        z[f"andere_{info.get('site')}_{u_}"] += 1
        if u_:
            for p in ps:
                erg[p].append((str(info.get("site")).lower(), u_, info.get("datum")))
        if n % 200 == 0:
            print(f"  andere {n}/{len(andere)}", flush=True)
    schreiben(erg, f"{AUS}/links_schnell.jsonl")
    print(f"FERTIG schnell: {dict(z)}", flush=True)


def schreiben(erg, datei):
    with open(datei, "w", encoding="utf-8") as fh:
        for p, v in erg.items():
            for dienst, u_, datum in v:
                fh.write(json.dumps(dict(pfad=p, dienst=dienst, urteil=u_, datum=datum), ensure_ascii=False) + "\n")


def pixiv(I):
    datei = f"{AUS}/links_pixiv.jsonl"
    fertig = set()
    if os.path.exists(datei):
        fertig = {json.loads(z)["pid"] for z in open(datei, encoding="utf-8")}
    je_id = collections.defaultdict(list)
    for p, urls in bilder():
        for u in urls:
            for m in I._PIXIV_URL_ID.findall(u):
                if int(m) not in fertig:
                    je_id[int(m)].append(p)
            m = _PXIMG.search(u)
            if m and int(m.group(4)) not in fertig:
                je_id[int(m.group(4))].append(p)
    band = {os.path.normcase(os.path.normpath(e["pfad"]))
            for e in json.load(open(f"{DATASETS}/band_merkmale/pfade.json", encoding="utf-8"))}
    im_band = {pid for pid, ps in je_id.items() if any(os.path.normcase(os.path.normpath(p)) in band for p in ps)}
    print(f"Pixiv-IDs offen: {len(je_id)} ({sum(map(len, je_id.values()))} Bilder), davon im Band {len(im_band)}",
          flush=True)
    z, t0, netz = collections.Counter(), time.time(), 0
    # 01.12. (User: nicht einen Tag warten): Band-Bilder zuerst, dann neueste Werke (KI-Aera) zuerst
    reihe = sorted(je_id.items(), key=lambda kv: (kv[0] not in im_band, -kv[0]))
    with open(datei, "a", encoding="utf-8") as fh:
        for n, (pid, ps) in enumerate(reihe, 1):
            info = I.pixiv_werk_info(pid)
            if info is None:
                netz += 1
                z["netzfehler"] += 1
                if netz >= 20:
                    time.sleep(300)
                    netz = 0
                continue
            netz = 0
            if info["ai"] == 2:
                u_ = "ki"
            elif info.get("datum") and info["datum"] < GRENZE:
                u_ = "mensch"
            elif info["ai"] == 1:
                u_ = "mensch_schwach"
            else:
                u_ = info["status"]
            z[u_] += 1
            for p in sorted(set(ps)):
                fh.write(json.dumps(dict(pfad=p, pid=pid, dienst="pixiv", urteil=u_, datum=info.get("datum")),
                                    ensure_ascii=False) + "\n")
            if n % 500 == 0:
                fh.flush()
                print(f"  {n}/{len(je_id)}  {dict(z)}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print(f"FERTIG pixiv: {dict(z)}", flush=True)


def bericht():
    je = collections.defaultdict(set)
    for f in glob.glob(f"{AUS}/links_*.jsonl"):
        for z in open(f, encoding="utf-8"):
            e = json.loads(z)
            if e["urteil"] in ("ki", "mensch", "mensch_schwach"):
                je[e["pfad"]].add((e["urteil"], e["dienst"]))
    z = collections.Counter()
    for p, v in je.items():
        u = {a for a, _ in v}
        z["widerspruch" if "ki" in u and len(u) > 1 else
          "ki" if "ki" in u else "mensch" if "mensch" in u else "mensch_schwach"] += 1
    print(f"Bilder mit Urteil: {len(je)} {dict(z)}")
    print("je Dienst:", dict(collections.Counter(f"{d}:{a}" for v in je.values() for a, d in v).most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schnell", action="store_true")
    ap.add_argument("--pixiv", action="store_true")
    ap.add_argument("--bericht", action="store_true")
    a = ap.parse_args()
    if a.bericht:
        return bericht()
    import imagesort as I
    if a.schnell:
        schnell(I)
    if a.pixiv:
        pixiv(I)


if __name__ == "__main__":
    main()

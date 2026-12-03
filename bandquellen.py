r"""bandquellen.py — Trainingsdaten aus der Vorab-Quellensuche im KI-Band (14.11.2026).

p8sx stuft im Band (Score 0.82-0.98) rund 19 % nachweislich menschliche Bilder als KI ein, flach ueber alle
Score-Stufen. Die Danbooru-Bildsuche liefert dafuer Belege: datierte Originale vor 08/2022 bzw. Kuenstler mit
sauberer Vor-KI-Historie (mensch) und Danbooru-KI-Tags (ki). Dieses Skript liest nur den Cache (features.db,
read-only) und baut daraus ein Manifest im aufbau3-Format; Split je Danbooru-Kuenstler (crc32), damit derselbe
Stil nie in Training und Test zugleich liegt.

    python bandquellen.py --stat           nur zaehlen
    python bandquellen.py --tags           Booru-Tags + Rating der Treffer holen (posts.json, ~1 Abfrage je 100)
    python bandquellen.py --dubletten      32x32-Pixel-Dubletten gegen alle Testbilder (KI-Kanaele, v2-Test)
    python bandquellen.py --manifest       <DATASETS>/bandquellen/manifest.jsonl schreiben

Schutz (schutz.py): SPERRE auf Booru-Allgemein-Tags immer; FIGUREN/FRANCHISEN auf character/copyright nur bei
Rating s/q/e. Ohne abgerufene Tags -> gesperrt (vorsichtig). WD-Tags danach per tags_pack.py auf dem Pack.
Ausgeschlossen: Treffer ohne Danbooru-Post (keine Tags), Posts aus dem Danbooru-Testpack, Pixel-Dubletten von
Testbildern.
"""
import argparse
import collections
import glob
import json
import os
import sqlite3
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schutz                                    # noqa: E402
from pfade import DATASETS, PROJEKT, SCHLUESSEL   # noqa: E402

DB = os.path.join(PROJEKT, "features.db")
KEY = os.path.join(SCHLUESSEL, "danbooru_key.txt")
MODELL = "sig2:p8sx_v1"
TRUST = 85
GRENZE = "2022-08"
ALIBI_MIN_POSTS, ALIBI_MIN_ALT = 50, 20
ORDNER = f"{DATASETS}/bandquellen"
ZIEL = f"{ORDNER}/manifest.jsonl"
POSTS = f"{ORDNER}/posts.json"
DUBL = f"{ORDNER}/dubletten.json"


def urteil(results):
    """Wie imagesort.quelle_urteil, nur die fuer Labels belastbaren Faelle. -> (label, art, eintrag) oder None."""
    tr = [r for r in results if r.get("similarity", 0) >= TRUST]
    for r in tr:
        if r.get("ai_verdict") in ("ai", "mixed"):
            return 1, "ki_beleg", r
    for r in tr:
        if r.get("date") and str(r["date"])[:7] < GRENZE:
            return 0, "mensch_beleg", r
    for r in tr:
        for tag, n, ki, alt in r.get("kuenstlerbilanz") or []:
            if n >= 5 and ki / n >= 0.5:
                return 1, "ki_kuenstler", r
            if ki == 0 and alt >= ALIBI_MIN_ALT and n >= ALIBI_MIN_POSTS:
                return 0, "mensch_kuenstler_alibi", r
            break
    return None


def kuenstler(r):
    kb = r.get("kuenstlerbilanz") or []
    return (kb[0][0] if kb else "") or r.get("artist") or f"post:{r.get('danbooru_id')}"


def split_von(k):
    x = zlib.crc32(f"bandquellen:{k}".encode()) % 20
    return "test" if x < 3 else "val" if x == 3 else "train"


def _laden(p, leer):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else leer


def danbooru_test_ids():
    ids = set()
    mf = f"{DATASETS}/danbooru_ab2023/manifest.jsonl"
    if os.path.exists(mf):
        for z in open(mf, encoding="utf-8"):
            e = json.loads(z)
            if e.get("split") == "test":
                ids.add(int(e["id"]))
    return ids


def roh():
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute("SELECT q.path, q.results_json, s.score FROM iqdb_lookup q JOIN ai_scores s "
                     "ON s.path=q.path AND s.model_name=?", (MODELL,)).fetchall()
    c.close()
    for p, js, s in rows:
        if "_ai_quarantine" in p:
            continue
        u = urteil(json.loads(js))
        if u is not None:
            yield p, s, u


def zeilen():
    posts = _laden(POSTS, {})
    dubl = set(_laden(DUBL, []))
    test_ids = danbooru_test_ids()
    for p, s, (label, art, r) in roh():
        did = r.get("danbooru_id")
        if not did:
            yield dict(datei=p, grund="ohne_post")
            continue
        if int(did) in test_ids:
            yield dict(datei=p, grund="danbooru_test")
            continue
        if p in dubl:
            yield dict(datei=p, grund="dublette_test")
            continue
        k = kuenstler(r)
        d = posts.get(str(did))
        txt = f"{r.get('character') or ''} {r.get('copyright') or ''}"
        if d is None:
            yield dict(danbooru_id=did, grund="gesperrt")          # ohne Tags kein Schutz-Nachweis
            continue
        if schutz.gesperrt_tags(d["tags"]) or (schutz.figurenregel_gilt(d["rating"]) and schutz.gesperrt_text(txt)):
            yield dict(danbooru_id=did, grund="gesperrt")
            continue
        yield dict(datei=p, label=label, art=art, score=round(s, 5), artist=k, split=split_von(k),
                   danbooru_id=did, rating=d["rating"], date=str(r.get("date") or "")[:10],
                   kanal=os.path.relpath(p, os.path.join(PROJEKT, "Kanaele")).split(os.sep)[0])


def tags_holen():
    import requests
    with open(KEY, encoding="utf-8") as f:
        login, key = f.read().strip().split(":", 1)
    posts = _laden(POSTS, {})
    ids = sorted({int(r["danbooru_id"]) for _, _, (_, _, r) in roh() if r.get("danbooru_id")} - {int(i) for i in posts})
    print(f"{len(ids)} Posts ohne Tags")
    for a in range(0, len(ids), 100):
        teil = ids[a:a + 100]
        r = requests.get("https://danbooru.donmai.us/posts.json", auth=(login, key), timeout=60,
                         params={"tags": "id:" + ",".join(map(str, teil)), "limit": 100,
                                 "only": "id,rating,tag_string_general"},
                         headers={"User-Agent": "imagesort/1.0 (private use)"})
        if r.status_code != 200:
            print("  Abbruch, Status", r.status_code)
            break
        for d in r.json():
            posts[str(d["id"])] = {"rating": d.get("rating"), "tags": (d.get("tag_string_general") or "").split()}
        print(f"  {a + len(teil)}/{len(ids)}", flush=True)
        time.sleep(1.0)
    os.makedirs(ORDNER, exist_ok=True)
    json.dump(posts, open(POSTS, "w", encoding="utf-8"))
    print(f"{len(posts)} Posts mit Tags ->", POSTS)


def test_daumen():
    """32x32-Daumen aller Testbilder (KI-Kanaele komplett, v2-Testsplit), zwischengespeichert in daten/."""
    from lesen import DATEN, Pack
    cache = os.path.join(DATEN, "test_daumen.npy")
    if os.path.exists(cache):
        return np.load(cache)
    from fp_kategorien import daumen
    from PIL import Image
    import io
    test = []
    for mf in glob.glob(f"{DATASETS}/telegram_ki/*/manifest.jsonl"):
        test += [json.loads(z).get("datei") for z in open(mf, encoding="utf-8")]
    test = [t for t in test if t and os.path.exists(t)]
    with ThreadPoolExecutor(16) as ex:
        vt = list(ex.map(daumen, test))
    pk = Pack("norm512")
    idx = [z["i"] for z in pk.m if z["split"] == "test"]

    def daumen_pack(i):
        try:
            im = Image.open(io.BytesIO(pk.bytes(i))).convert("L").resize((32, 32), Image.BILINEAR)
        except Exception:
            return None
        v = np.asarray(im, np.float32).ravel()
        v -= v.mean()
        return v / (np.linalg.norm(v) + 1e-6)
    with ThreadPoolExecutor(16) as ex:
        vt += list(ex.map(daumen_pack, idx))
    T = np.stack([v for v in vt if v is not None]).astype(np.float32)
    np.save(cache, T)
    return T


def dubletten_von(pfade):
    """Pfade, deren 32x32-Daumen (Cosinus >= 0.97) einem Testbild gleicht."""
    from fp_kategorien import daumen
    with ThreadPoolExecutor(16) as ex:
        vb = list(ex.map(daumen, pfade))
    T = test_daumen()
    B = np.stack([v if v is not None else np.zeros(1024, np.float32) for v in vb])
    treffer = set()
    for a in range(0, len(T), 20000):
        sim = B @ T[a:a + 20000].T
        treffer |= set(np.flatnonzero(sim.max(1) >= 0.97).tolist())
    return {pfade[i] for i in treffer if vb[i] is not None}, len(T)


def dubletten():
    band = sorted({p for p, _, _ in roh()})
    out, n = dubletten_von(band)
    os.makedirs(ORDNER, exist_ok=True)
    json.dump(sorted(out), open(DUBL, "w", encoding="utf-8"))
    print(f"{len(out)} Band-Bilder sind Dubletten von Testbildern ({n} Testbilder) ->", DUBL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stat", action="store_true")
    ap.add_argument("--tags", action="store_true")
    ap.add_argument("--dubletten", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    a = ap.parse_args()
    if a.tags:
        return tags_holen()
    if a.dubletten:
        return dubletten()
    Z = list(zeilen())
    ok = [e for e in Z if not e.get("grund")]
    print(f"{len(Z)} belegte Bilder; raus: {dict(collections.Counter(e['grund'] for e in Z if e.get('grund')))}")
    print(collections.Counter(e["art"] for e in ok))
    for lab in (0, 1):
        g = [e for e in ok if e["label"] == lab]
        print(f"label {lab}: {len(g)} Bilder, {len({e['artist'] for e in g})} Kuenstler, "
              f"{len({e['kanal'] for e in g})} Kanaele, Split {dict(collections.Counter(e['split'] for e in g))}, "
              f"Rating {dict(collections.Counter(e['rating'] for e in g))}")
    if a.manifest:
        os.makedirs(ORDNER, exist_ok=True)
        with open(ZIEL, "w", encoding="utf-8") as f:
            for e in Z:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print("->", ZIEL)


if __name__ == "__main__":
    main()

r"""kanal_stichprobe.py — measure the production channel filter (imagesort ai-cleanup, KANAL_POST_MIN) on owner labels.

The filter estimates P(AI) for every image in the p8sx review band (0.5 <= score < 0.9999) from its score step and
the AI share of its channel, with rates fitted by regression over the channels — never checked against labels. This
draws a random sample of band images stratified by that P(AI) (including the part below the threshold, which the
review never shows), the owner labels it blind (human / AI), and the evaluation compares measured AI rates per stratum
with the estimate and recomputes, per threshold, clicks vs. AI left in the collection.

    python kanal_stichprobe.py ziehen [--je 60]     sample, protection check (schutz.py), photo gate, copy to daten/
    python kanal_stichprobe.py quelle [--max 100]   reverse search via SauceNAO (imagesort.lookup_source; quota
                                                    100/day, 4 per 30 s) — unlabelled / unsure images first
    python kanal_stichprobe.py iqdb                 reverse search via iqdb.org (8 boorus, no quota; one at a time)
    python kanal_stichprobe.py kuenstler            re-judge queried images with the Danbooru artist's record
                                                    (posts / AI-tagged / before 08-2022; no SauceNAO quota)
    python kanal_stichprobe.py merken               trusted sources -> features.db table bild_quelle (artist,
                                                    characters, series, rating, date, AI tag, original URL, sizes)
    python kanal_stichprobe.py upgrade_probe        dry run: better versions from Danbooru/yande.re into
                                                    <project>/_upgrade_probelauf (nothing is replaced)
    python kanal_stichprobe.py labeln               1 = human, 2 = AI, 3 = unsure, S skip, Z undo, Q quit
    python kanal_stichprobe.py auswerten

Copies go to daten/kanal_stichprobe/ (originals are only read, never moved); labels to daten/kanal_stichprobe.db.
The SauceNAO verdict is one-sided: a trusted hit dated before the AI era proves human, a Danbooru 'ai-generated' tag is
strong AI evidence, no hit proves nothing. It is shown in the labelling window as a hint.
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402
from pfade import PROJEKT                         # noqa: E402
from schutz import SCHWELLE, figurenregel_gilt, gesperrt_text, gesperrt_wd   # noqa: E402

STUFEN = ((0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01))
SCHWELLEN = (0.1, 0.3, 0.5, 0.7)
DB = os.path.join(DATEN, "kanal_stichprobe.db")
KOPIEN = os.path.join(DATEN, "kanal_stichprobe")
FIGUR_SCHWELLE = 0.75
P8 = "sig2:p8sx_v1"


def wurzel():
    return PROJEKT.replace("\\", "/") + "/Kanaele"       # Pfadform wie im Produktions-Cache


def db_oeffnen():
    db = sqlite3.connect(DB)
    db.execute("CREATE TABLE IF NOT EXISTS probe (id INTEGER PRIMARY KEY, pfad TEXT UNIQUE, kopie TEXT, kanal TEXT, "
               "score REAL, p_ki REAL, stufe INTEGER, label TEXT, ts REAL)")
    try:
        db.execute("ALTER TABLE probe ADD COLUMN quelle TEXT")
    except sqlite3.OperationalError:
        pass
    try:
        db.execute("ALTER TABLE probe ADD COLUMN iqdb TEXT")     # Rohtreffer von iqdb.org (JSON), kein Kontingent
    except sqlite3.OperationalError:
        pass
    db.execute("CREATE TABLE IF NOT EXISTS band (stufe INTEGER PRIMARY KEY, n_cache INTEGER, n_gezogen INTEGER, "
               "n_foto INTEGER, n_gesperrt INTEGER, n_fehlt INTEGER)")
    return db


def stufe_von(p):
    return next(i for i, (lo, hi) in enumerate(STUFEN) if lo <= p < hi)


def ziehen(a):
    sys.path.insert(0, PROJEKT)
    import imagesort as I                         # gleiche Rechnung wie die Produktion
    from imgutils.tagging import get_wd14_tags
    w = wurzel()
    cache = I.AiScoreCache()
    with cache._lock:
        rows = cache._conn.execute("SELECT path, score FROM ai_scores WHERE model_name=? AND path >= ? AND path < ?",
                                   (P8, w, w + "\U0010ffff")).fetchall()
    rows = [(p, s) for p, s in rows if "_ai_quarantine" not in p]
    prior = I.KanalPrior(w, [p for p, _ in rows], cache)
    band = [(p, s) for p, s in rows if I.P8SX_HIGH <= s < I.P8SX_AUTO and not prior._alibi(p)]
    nach = {i: [] for i in range(len(STUFEN))}
    for p, s in band:
        pk = prior.p_ki(p, s)
        nach[stufe_von(pk)].append((p, s, pk))
    print(f"Band {len(band)}: " + ", ".join(f"{STUFEN[i][0]:.1f}-{min(1, STUFEN[i][1]):.1f}: {len(v)}"
                                             for i, v in nach.items()), flush=True)
    db = db_oeffnen()
    os.makedirs(KOPIEN, exist_ok=True)
    foto_c = I.RealPhotoCache()
    rng = random.Random(1002)
    for i, kand in nach.items():
        rng.shuffle(kand)
        ok = foto = gesperrt = fehlt = gezogen = 0
        for p, s, pk in kand:
            if ok >= a.je:
                break
            gezogen += 1
            if not os.path.exists(p):
                fehlt += 1
                continue
            try:
                if I.is_real_photo(p, cache=foto_c):      # Foto-Gate: kaeme nie ins Review
                    foto += 1
                    continue
                r, g, ch = get_wd14_tags(p, model_name="EVA02_Large", general_threshold=SCHWELLE,
                                         character_threshold=FIGUR_SCHWELLE)
            except Exception:
                fehlt += 1
                continue
            rating = max(r, key=r.get)
            if gesperrt_wd(g, r) or (figurenregel_gilt(rating) and gesperrt_text(" ".join(ch).replace("_", " "))):
                gesperrt += 1                             # schutz.py: nie kopieren, nie zeigen, Pfad nicht speichern
                continue
            ziel = os.path.join(KOPIEN, f"s{i}_{ok:03d}{os.path.splitext(p)[1].lower()}")
            shutil.copy2(p, ziel)
            db.execute("INSERT OR IGNORE INTO probe (pfad, kopie, kanal, score, p_ki, stufe) VALUES (?,?,?,?,?,?)",
                       (p, ziel, I.kanal_von(p, w), s, pk, i))
            ok += 1
        db.execute("INSERT OR REPLACE INTO band VALUES (?,?,?,?,?,?)", (i, len(kand), gezogen, foto, gesperrt, fehlt))
        db.commit()
        print(f"  Stufe {i}: {ok} Bilder (gezogen {gezogen}, Fotos {foto}, gesperrt {gesperrt}, fehlt {fehlt})",
              flush=True)
    foto_c.close()
    print(f"FERTIG -> {KOPIEN}")


DANBOORU = "https://danbooru.donmai.us"
KEIN_KUENSTLER = {"banned_artist", "unknown_artist", "anonymous_artist", "artist_request", "third-party_edit",
                  "anonymous", "unknown"}


def _danbooru(pfad, **params):
    import requests
    for versuch in range(3):
        try:
            r = requests.get(DANBOORU + pfad, params=params, timeout=20,
                             headers={"User-Agent": "imagesort/1.0 (private use)"})
            if r.status_code == 200:
                time.sleep(0.5)                         # freundlich bleiben
                return r.json()
            if r.status_code == 429:
                time.sleep(5)
                continue
            return None
        except Exception:
            time.sleep(2)
    return None


def kuenstler_statistik(db, danbooru_id):
    """Kuenstler eines Danbooru-Posts -> [(tag, posts, davon KI-markiert, davon vor 08/2022)], in der DB gecacht.
    Ein Kuenstler mit vielen Posts und keinem KI-Tag ist ein viel staerkeres Mensch-Indiz als ein einzelner Post."""
    db.execute("CREATE TABLE IF NOT EXISTS kuenstler (tag TEXT PRIMARY KEY, posts INTEGER, ki INTEGER, alt INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS post_kuenstler (danbooru_id INTEGER PRIMARY KEY, tags TEXT)")
    row = db.execute("SELECT tags FROM post_kuenstler WHERE danbooru_id=?", (int(danbooru_id),)).fetchone()
    if row is None:
        d = _danbooru(f"/posts/{int(danbooru_id)}.json")
        if d is None:
            return []
        row = (d.get("tag_string_artist") or "",)
        db.execute("INSERT OR REPLACE INTO post_kuenstler VALUES (?, ?)", (int(danbooru_id), row[0]))
        db.commit()
    out = []
    for tag in row[0].split():
        if tag in KEIN_KUENSTLER:
            continue
        st = db.execute("SELECT posts, ki, alt FROM kuenstler WHERE tag=?", (tag,)).fetchone()
        if st is None:
            zahl = []
            for q in (tag, f"{tag} ai-generated", f"{tag} date:<2022-08-01"):
                d = _danbooru("/counts/posts.json", tags=q)
                zahl.append(None if d is None else int((d.get("counts") or {}).get("posts") or 0))
            if None in zahl:
                continue
            st = tuple(zahl)
            db.execute("INSERT OR REPLACE INTO kuenstler VALUES (?, ?, ?, ?)", (tag,) + st)
            db.commit()
        out.append((tag,) + tuple(st))
    return out


def urteil(res, kst=None):
    """SauceNAO-Ergebnis -> (kurz, text) fuer Fenster und Auswertung. Einseitig: kein Treffer heisst nichts.
    kst(danbooru_id) -> kuenstler_statistik; ohne kst kein Kuenstler-Abgleich."""
    if res.get("error"):
        return None, None
    tr = [r for r in res["results"] if r["similarity"] >= 85.0]      # SAUCENAO_TRUST_SIMILARITY
    for r in tr:
        if r.get("ai_verdict") == "ai":
            return "ki_beleg", f"Danbooru: als KI gekennzeichnet ({r['similarity']:.0f} %)"
    for r in tr:
        if r.get("date") and str(r["date"])[:7] < "2022-08":
            return "mensch_beleg", f"{r['site']} {str(r['date'])[:10]} ({r['similarity']:.0f} %) — vor der KI-Aera"
    for r in (tr if kst else []):
        if not r.get("danbooru_id"):
            continue
        for tag, n, ki, alt in kst(r["danbooru_id"]):
            name = tag.replace("_", " ")
            if n >= 5 and ki / n >= 0.5:
                return "ki_kuenstler", f"Kuenstler {name}: {ki} von {n} Posts KI-markiert — KI-Indiz ({r['similarity']:.0f} %)"
            if ki == 0 and alt >= 10:
                return "mensch_kuenstler", (f"Kuenstler {name}: {n} Posts, keiner KI-markiert, {alt} vor 08/2022 "
                                            f"— starkes Mensch-Indiz ({r['similarity']:.0f} %)")
            if ki == 0 and n >= 30:
                return "mensch_kuenstler_neu", (f"Kuenstler {name}: {n} Posts, keiner KI-markiert, aber erst seit "
                                                f"2022 aktiv — Mensch-Indiz ({r['similarity']:.0f} %)")
            if ki > 0:
                return "kuenstler_gemischt", f"Kuenstler {name}: {ki} von {n} Posts KI-markiert ({r['similarity']:.0f} %)"
    for r in tr:
        if r.get("ai_verdict") == "clean":
            return "danbooru_ohne_ki", (f"Danbooru {r.get('artist') or ''} {str(r.get('date') or '')[:10]} ohne KI-Tag "
                                        f"({r['similarity']:.0f} %) — schwaches Mensch-Indiz").replace("  ", " ")
    if tr:
        r = tr[0]
        return "treffer", (f"{r['site']} {r.get('artist') or ''} {str(r.get('date') or '')[:10]} "
                           f"({r['similarity']:.0f} %) — kein Beleg").replace("  ", " ")
    if res["results"]:
        return "schwach", f"nur schwache Treffer ({res['results'][0]['similarity']:.0f} %) — belegt nichts"
    return "kein", "kein Treffer — sagt nichts"


def quelle(a):
    import json
    sys.path.insert(0, PROJEKT)
    import imagesort as I
    db = db_oeffnen()
    rows = db.execute("SELECT id, kopie, label FROM probe WHERE quelle IS NULL ORDER BY id").fetchall()
    reihe = list(range(len(rows)))
    random.Random(7).shuffle(reihe)
    # zuerst, was noch offen oder unsicher ist (dort hilft ein Beleg beim Labeln), dann der Rest
    rows = sorted((rows[i] for i in reihe), key=lambda r: 0 if r[2] in (None, "unsicher") else 1)
    cache = I.SourceCache()
    n = 0
    try:
        for i, kopie, _ in rows:
            if n >= a.max:
                break
            res = I.lookup_source(kopie, cache=cache)
            if res.get("error"):
                if "429" in res["error"]:          # 30-s-Takt oder Tageskontingent: einmal warten, dann Stopp
                    print(f"  {res['error']} — warte 35 s", flush=True)
                    time.sleep(35)
                    res = I.lookup_source(kopie, cache=cache)
                if res.get("error"):
                    print(f"  STOP: {res['error']}", flush=True)
                    break
            kurz, text = urteil(res, lambda did: kuenstler_statistik(db, did))
            db.execute("UPDATE probe SET quelle=? WHERE id=?", (json.dumps({"urteil": kurz, "text": text}), i))
            db.commit()
            if not res.get("cached"):
                n += 1
            print(f"  {n:3d}  {kurz:12s} {text}  (heute noch {res.get('remaining_day')})", flush=True)
            if res.get("remaining_day") == 0:
                print("  Tageskontingent aufgebraucht.")
                break
            if res.get("remaining_short") == 0:
                time.sleep(31)
    finally:
        cache.close()
    print(f"FERTIG: {n} Abfragen")


def bewerten(db, I, cache, i, kopie):
    """SauceNAO (nur aus dem Cache) + iqdb.org zusammen -> urteil mit Kuenstler-Abgleich -> Spalte quelle."""
    treffer = []
    res = I.lookup_source(kopie, cache=cache) if cache.get(kopie) is not None else None
    if res and not res.get("error"):
        treffer += res["results"]
    q = db.execute("SELECT iqdb FROM probe WHERE id=?", (i,)).fetchone()[0]
    if q:
        treffer += json.loads(q)
    if res is None and not q:
        return None
    treffer.sort(key=lambda r: -r["similarity"])
    kurz, text = urteil({"results": treffer}, lambda did: kuenstler_statistik(db, did))
    db.execute("UPDATE probe SET quelle=? WHERE id=?", (json.dumps({"urteil": kurz, "text": text}), i))
    db.commit()
    return kurz


def kuenstler(a):
    """Alle abgefragten Bilder (SauceNAO-Cache + iqdb, kein Kontingent) mit Kuenstler-Abgleich neu bewerten."""
    import collections
    sys.path.insert(0, PROJEKT)
    import imagesort as I
    db = db_oeffnen()
    cache = I.SourceCache()
    z = collections.Counter()
    try:
        for i, kopie in db.execute("SELECT id, kopie FROM probe WHERE quelle IS NOT NULL OR iqdb IS NOT NULL").fetchall():
            z[bewerten(db, I, cache, i, kopie)] += 1
    finally:
        cache.close()
    print(dict(z))


IQDB_URL = "https://iqdb.org/"          # Formular-Upload wie im Browser; robots.txt sperrt nur /?url= und Unterseiten
_IQDB_BLOCK = re.compile(r"<table><tr><th>(Best match|Additional match|Possible match)</th>(.*?)</table>", re.S)


def iqdb_abfrage(pfad):
    """iqdb.org (Danbooru, Gelbooru, yande.re, Konachan, Zerochan, e-shuushuu, Sankaku, Anime-Pictures) ->
    Treffer im SauceNAO-Format; Danbooru-Treffer >= 85 % mit Datum/KI-Tag/Kuenstler angereichert. None bei Fehler."""
    import io
    import requests
    from PIL import Image
    sys.path.insert(0, PROJEKT)
    import imagesort as I
    im = Image.open(pfad).convert("RGB")
    im.thumbnail((1000, 1000))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    try:
        r = requests.post(IQDB_URL, files={"file": ("bild.jpg", buf.getvalue(), "image/jpeg")}, timeout=90,
                          headers={"User-Agent": "imagesort/1.0 (private use)"})
    except Exception:
        return None
    if r.status_code != 200:
        return None
    out = []
    for art, html in _IQDB_BLOCK.findall(r.text):
        m_url = re.search(r'<a href="([^"]+)"', html)
        m_sim = re.search(r"(\d+)% similarity", html)
        if not m_url or not m_sim:
            continue
        url = m_url.group(1)
        url = "https:" + url if url.startswith("//") else url
        m_site = re.search(r'class="service-icon">([^<]+)', html)
        e = {"similarity": float(m_sim.group(1)), "site": (m_site.group(1).strip() if m_site else "?") + " (iqdb)",
             "artist": "", "title": "", "urls": [url], "pixiv_id": None, "danbooru_id": None}
        m_db = re.search(r"danbooru\.donmai\.us/posts/(\d+)", url)
        if m_db:
            e["danbooru_id"] = int(m_db.group(1))
        out.append(e)
    for e in out:
        if e["similarity"] < 85.0:
            continue
        if e["danbooru_id"]:
            info = I._danbooru_post_info(e["danbooru_id"])
            if info:
                e["date"], e["ai_tags"], e["ai_verdict"] = info.get("date"), info.get("ai_tags") or [], info.get("ai_verdict")
                e["artist"] = info.get("artist") or ""
        elif "yande.re" in e["urls"][0]:
            e["date"] = I._yandere_created_at(e["urls"][0])
    return out


def iqdb(a):
    """Alle Stichprobenbilder ohne iqdb-Ergebnis abfragen (offene/unsichere zuerst), freundlich: eins nach dem
    anderen mit Pause."""
    import collections
    sys.path.insert(0, PROJEKT)
    import imagesort as I
    db = db_oeffnen()
    rows = db.execute("SELECT id, kopie, label FROM probe WHERE iqdb IS NULL ORDER BY id").fetchall()
    reihe = list(range(len(rows)))
    random.Random(7).shuffle(reihe)
    rows = sorted((rows[i] for i in reihe), key=lambda r: 0 if r[2] in (None, "unsicher") else 1)
    cache = I.SourceCache()
    z = collections.Counter()
    fehler = 0
    try:
        for n, (i, kopie, _) in enumerate(rows, 1):
            tr = iqdb_abfrage(kopie)
            if tr is None:
                fehler += 1
                print(f"  {n:3d}  Fehler ({fehler})", flush=True)
                if fehler >= 5:
                    print("  STOP: iqdb.org antwortet nicht")
                    break
                time.sleep(30)
                continue
            fehler = 0
            db.execute("UPDATE probe SET iqdb=? WHERE id=?", (json.dumps(tr, ensure_ascii=False), i))
            db.commit()
            kurz = bewerten(db, I, cache, i, kopie)
            z[kurz] += 1
            best = f"{tr[0]['similarity']:.0f} % {tr[0]['site']}" if tr else "-"
            print(f"  {n:3d}  {kurz or '-':20s} bester iqdb-Treffer {best}", flush=True)
            time.sleep(4)
    finally:
        cache.close()
    print(f"FERTIG {dict(z)}")


QUELLEN_SCHEMA = """CREATE TABLE IF NOT EXISTS bild_quelle (
    md5 TEXT NOT NULL,            -- md5 der dekodierten RGB-Pixel: bleibt beim Verschieben und Nachtaggen gleich
    path TEXT,                    -- letzter bekannter Pfad
    seite TEXT NOT NULL, post_id TEXT NOT NULL, url TEXT, aehnlichkeit REAL,
    kuenstler TEXT, figuren TEXT, serie TEXT, rating TEXT, datum TEXT, ki_tag TEXT,
    breite INTEGER, hoehe INTEGER, lokal_breite INTEGER, lokal_hoehe INTEGER,
    datei_url TEXT, booru_md5 TEXT, original_quelle TEXT, eingetragen REAL,
    PRIMARY KEY (md5, seite, post_id))"""


def _post_voll(db, seite, pid):
    """Danbooru/yande.re-Post komplett (in kanal_stichprobe.db gecacht) -> einheitliches dict oder None."""
    db.execute("CREATE TABLE IF NOT EXISTS post_voll (seite TEXT, post_id TEXT, json TEXT, PRIMARY KEY (seite, post_id))")
    row = db.execute("SELECT json FROM post_voll WHERE seite=? AND post_id=?", (seite, str(pid))).fetchone()
    if row:
        return json.loads(row[0])
    if seite == "danbooru":
        d = _danbooru(f"/posts/{int(pid)}.json")
        if not d:
            return None
        meta = set((d.get("tag_string_meta") or "").split())
        e = {"kuenstler": d.get("tag_string_artist"), "figuren": d.get("tag_string_character"),
             "serie": d.get("tag_string_copyright"), "rating": d.get("rating"), "datum": d.get("created_at"),
             "ki_tag": " ".join(sorted(meta & {"ai-generated", "ai-assisted"})), "breite": d.get("image_width"),
             "hoehe": d.get("image_height"), "datei_url": d.get("file_url"), "booru_md5": d.get("md5"),
             "original_quelle": d.get("source")}
    else:
        import requests
        try:
            r = requests.get("https://yande.re/post.json", params={"tags": f"id:{int(pid)}"}, timeout=20,
                             headers={"User-Agent": "imagesort/1.0 (private use)"})
            p = (r.json() or [None])[0] if r.status_code == 200 else None
        except Exception:
            p = None
        time.sleep(0.5)
        if not p:
            return None
        import datetime as dt
        e = {"kuenstler": None, "figuren": None, "serie": None, "rating": p.get("rating"),
             "datum": dt.datetime.fromtimestamp(p["created_at"]).isoformat() if p.get("created_at") else None,
             "ki_tag": "", "breite": p.get("width"), "hoehe": p.get("height"), "datei_url": p.get("file_url"),
             "booru_md5": p.get("md5"), "original_quelle": p.get("source"), "tags": p.get("tags")}
    db.execute("INSERT OR REPLACE INTO post_voll VALUES (?, ?, ?)", (seite, str(pid), json.dumps(e)))
    db.commit()
    return e


def merken(a):
    """Gesicherte Quellen (>= 85 %, SauceNAO + iqdb) der Stichprobe in features.db/bild_quelle schreiben: Kuenstler,
    Figuren, Serie, Rating, Datum, KI-Tag, Original-URL, Booru-Aufloesung vs. lokale. Schluessel = md5 der Datei."""
    import collections
    import hashlib
    from PIL import Image
    sys.path.insert(0, PROJEKT)
    import imagesort as I
    db = db_oeffnen()
    fdb = sqlite3.connect(os.path.join(PROJEKT, "features.db"), timeout=60)
    fdb.execute("PRAGMA synchronous=NORMAL")
    fdb.execute(QUELLEN_SCHEMA)
    fdb.execute("CREATE INDEX IF NOT EXISTS bild_quelle_path ON bild_quelle(path)")
    cache = I.SourceCache()
    z = collections.Counter()
    try:
        for i, pfad, kopie, q in db.execute("SELECT id, pfad, kopie, iqdb FROM probe").fetchall():
            treffer = list(json.loads(q)) if q else []
            if cache.get(kopie) is not None:
                treffer += I.lookup_source(kopie, cache=cache)["results"]
            posts = {}
            for r in treffer:
                if r["similarity"] < 85.0:
                    continue
                url = (r.get("urls") or [""])[0]
                m = re.search(r"yande\.re/post/show/(\d+)", " ".join(r.get("urls") or []))
                if r.get("danbooru_id"):
                    k = ("danbooru", str(r["danbooru_id"]))
                elif m:
                    k = ("yande.re", m.group(1))
                else:
                    k = (re.sub(r"^\d+:\s*", "", r["site"].replace(" (iqdb)", "")).lower(), url)   # "5: Pixiv Images"
                if k not in posts or posts[k][0] < r["similarity"]:
                    posts[k] = (r["similarity"], url)
            if not posts:
                continue
            datei = pfad if os.path.exists(pfad) else kopie         # Kopie ist byte-gleich (copy2)
            with Image.open(datei) as im:
                lb, lh = im.size
                md5 = hashlib.md5(im.convert("RGB").tobytes()).hexdigest()   # Pixel-md5: Tags/EXIF aendern ihn nicht
            for (seite, pid), (sim, url) in posts.items():
                e = _post_voll(db, seite, pid) if seite in ("danbooru", "yande.re") else None
                e = e or {}
                fdb.execute("INSERT OR REPLACE INTO bild_quelle VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (md5, pfad, seite, pid, url, sim, e.get("kuenstler"), e.get("figuren"), e.get("serie"),
                             e.get("rating"), e.get("datum"), e.get("ki_tag"), e.get("breite"), e.get("hoehe"), lb, lh,
                             e.get("datei_url"), e.get("booru_md5"), e.get("original_quelle"), time.time()))
                z[seite] += 1
            fdb.commit()
            z["bilder"] += 1
    finally:
        cache.close()
        fdb.close()
    print(dict(z))


UPGRADE_ORDNER = os.path.join(PROJEKT, "_upgrade_probelauf")
UPGRADE_MIN_AEHNLICH = 90.0     # Booru-Treffer mindestens so aehnlich
UPGRADE_MIN_PIXEL = 1.3         # Booru-Datei mindestens so viel mehr Pixel als lokal
UPGRADE_MIN_PSNR = 28.0         # nach dem Download: verkleinert auf lokale Groesse mindestens so nah (dB)


def _psnr(a, b):
    import numpy as np
    x = np.asarray(a, np.float32)
    y = np.asarray(b, np.float32)
    mse = float(np.mean((x - y) ** 2))
    return 99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def upgrade_probe(a):
    """Probelauf: bessere Fassungen der Stichprobenbilder von Danbooru/yande.re in einen Pruefordner laden, nichts
    ersetzen. Je Bild: NNN_alt (Kopie lokal), NNN_neu (Download), NNN_vergleich.jpg; dazu liste.csv.
    Nur exakt dasselbe Bild: Aehnlichkeit >= 90 %, Seitenverhaeltnis auf 1 %, nach dem Download Pixelvergleich
    (PSNR auf lokaler Groesse). Schutz-Pruefung (schutz.py) auf jede Datei, bevor sie gespeichert wird."""
    import csv
    import io
    import requests
    from PIL import Image, ImageDraw
    from imgutils.tagging import get_wd14_tags
    fdb = sqlite3.connect(f"file:{os.path.join(PROJEKT, 'features.db')}?mode=ro", uri=True)
    rows = fdb.execute("SELECT md5, path, seite, post_id, aehnlichkeit, breite, hoehe, lokal_breite, lokal_hoehe, "
                       "datei_url, kuenstler FROM bild_quelle WHERE seite IN ('danbooru', 'yande.re') AND "
                       "datei_url IS NOT NULL AND aehnlichkeit >= ? AND breite * hoehe >= ? * lokal_breite * lokal_hoehe",
                       (UPGRADE_MIN_AEHNLICH, UPGRADE_MIN_PIXEL)).fetchall()
    beste = {}
    for r in rows:
        md5, _, _, _, _, b, h, lb, lh = r[:9]
        if abs(b / h - lb / lh) / (lb / lh) > 0.01:
            continue
        if md5 not in beste or b * h > beste[md5][5] * beste[md5][6]:
            beste[md5] = r
    db = db_oeffnen()
    os.makedirs(UPGRADE_ORDNER, exist_ok=True)
    liste = []
    for n, (md5, pfad, seite, pid, sim, b, h, lb, lh, url, kue) in enumerate(beste.values(), 1):
        lokal = pfad if os.path.exists(pfad) else db.execute("SELECT kopie FROM probe WHERE pfad=?", (pfad,)).fetchone()[0]
        e = {"nr": n, "pfad": pfad, "quelle": f"{seite} {pid}", "kuenstler": kue or "", "aehnlich": sim,
             "lokal": f"{lb}x{lh}", "booru": f"{b}x{h}", "psnr": "", "ergebnis": ""}
        try:
            r = requests.get(url, timeout=120, headers={"User-Agent": "imagesort/1.0 (private use)"})
            time.sleep(1.0)
            if r.status_code != 200:
                e["ergebnis"] = f"Download HTTP {r.status_code}"
                liste.append(e)
                continue
            daten = r.content
            neu = Image.open(io.BytesIO(daten))
            neu.load()
            # schutz.py: pruefen, BEVOR irgendetwas gespeichert wird
            rt, g, ch = get_wd14_tags(neu.convert("RGB"), model_name="EVA02_Large", general_threshold=SCHWELLE,
                                      character_threshold=FIGUR_SCHWELLE)
            rating = max(rt, key=rt.get)
            if gesperrt_wd(g, rt) or (figurenregel_gilt(rating) and gesperrt_text(" ".join(ch).replace("_", " "))):
                liste.append({"nr": n, "ergebnis": "gesperrt (schutz.py) — nicht gespeichert"})
                continue
            alt = Image.open(lokal).convert("RGB")
            klein = neu.convert("RGB").resize(alt.size, Image.LANCZOS)
            p = _psnr(alt, klein)
            e["psnr"] = f"{p:.1f}"
            if p < UPGRADE_MIN_PSNR:
                e["ergebnis"] = "verworfen: anderes Bild/Variante (Pixelvergleich)"
                liste.append(e)
                continue
            endung = os.path.splitext(url.split("?")[0])[1].lower() or ".jpg"
            with open(os.path.join(UPGRADE_ORDNER, f"{n:03d}_neu{endung}"), "wb") as f:
                f.write(daten)
            shutil.copy2(lokal, os.path.join(UPGRADE_ORDNER, f"{n:03d}_alt{os.path.splitext(lokal)[1].lower()}"))
            # Vergleichsbild: beide auf gleiche Hoehe, nebeneinander, mit Groesse
            hh = 900
            l1 = alt.resize((max(1, round(alt.width * hh / alt.height)), hh), Image.LANCZOS)
            l2 = neu.convert("RGB").resize((max(1, round(neu.width * hh / neu.height)), hh), Image.LANCZOS)
            v = Image.new("RGB", (l1.width + l2.width + 20, hh + 40), (26, 32, 44))
            v.paste(l1, (0, 40))
            v.paste(l2, (l1.width + 20, 40))
            d = ImageDraw.Draw(v)
            d.text((8, 12), f"ALT  {alt.width}x{alt.height}  {os.path.getsize(lokal) // 1024} KB", fill=(226, 232, 240))
            d.text((l1.width + 28, 12), f"NEU  {neu.width}x{neu.height}  {len(daten) // 1024} KB  ({seite}, "
                                        f"PSNR {p:.1f} dB)", fill=(246, 224, 94))
            v.save(os.path.join(UPGRADE_ORDNER, f"{n:03d}_vergleich.jpg"), quality=90)
            e["ergebnis"] = "ok"
        except Exception as ex:
            e["ergebnis"] = f"Fehler: {type(ex).__name__}"
        liste.append(e)
        print(f"  {n:3d}  {e['ergebnis']:45s} {e.get('lokal', '')} -> {e.get('booru', '')}  PSNR {e.get('psnr', '')}",
              flush=True)
    with open(os.path.join(UPGRADE_ORDNER, "liste.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["nr", "ergebnis", "psnr", "lokal", "booru", "aehnlich", "quelle",
                                          "kuenstler", "pfad"], delimiter=";")
        w.writeheader()
        for e in liste:
            w.writerow(e)
    print(f"FERTIG: {sum(1 for e in liste if e['ergebnis'] == 'ok')} Upgrades von {len(liste)} Kandidaten "
          f"-> {UPGRADE_ORDNER}")


def labeln(a):
    import tkinter as tk
    from PIL import Image, ImageTk
    db = db_oeffnen()
    wo = "label = 'unsicher'" if a.unsicher else "label IS NULL"       # --unsicher: zweiter Blick, jetzt mit Quelle
    offen = [(i, k) for i, k in db.execute(f"SELECT id, kopie FROM probe WHERE {wo}")]
    if a.unsicher:
        offen.sort(key=lambda r: 0 if db.execute("SELECT quelle FROM probe WHERE id=?", (r[0],)).fetchone()[0] else 1)
    hinweis = {}
    for i, q in db.execute("SELECT id, quelle FROM probe WHERE quelle IS NOT NULL"):
        try:
            import json
            hinweis[i] = json.loads(q).get("text") or ""
        except ValueError:
            pass
    if not a.unsicher:
        random.Random(7).shuffle(offen)             # Stufen gemischt, Score unsichtbar: blind labeln
    n_fertig = db.execute("SELECT count(*) FROM probe WHERE label IS NOT NULL").fetchone()[0]
    print(f"{n_fertig} gelabelt, {len(offen)} offen", flush=True)
    if not offen:
        return
    farbe = {"mensch": "#2f855a", "ki": "#c53030", "unsicher": "#718096"}
    root = tk.Tk()
    root.title("Stichprobe KI / Mensch")
    root.configure(bg="#1a202c")
    root.geometry("1200x950")
    bild = tk.Label(root, bg="#0a0e14")
    bild.pack(expand=True, fill="both", padx=10, pady=10)
    status = tk.StringVar()
    quelltext = tk.StringVar()
    tk.Label(root, textvariable=quelltext, bg="#1a202c", fg="#f6e05e", font=("Segoe UI", 12)).pack(pady=2)
    tk.Label(root, textvariable=status, bg="#1a202c", fg="#e2e8f0", font=("Segoe UI", 13)).pack(pady=4)
    tk.Label(root, text="1 = Mensch     2 = KI     3 = weiß nicht     S = überspringen     Z = zurück     Q = beenden",
             bg="#1a202c", fg="#a0aec0", font=("Segoe UI", 11)).pack(pady=(0, 10))
    z = {"i": 0, "verlauf": [], "n": n_fertig}

    def zeigen():
        if z["i"] >= len(offen):
            status.set("Fertig — danke! Fenster kann geschlossen werden.")
            bild.config(image="", text="")
            return
        try:
            im = Image.open(offen[z["i"]][1]).convert("RGB")
            im.thumbnail((max(200, root.winfo_width() - 40), max(200, root.winfo_height() - 120)))
            ph = ImageTk.PhotoImage(im)
            bild.config(image=ph, text="")
            bild.image = ph
        except Exception as e:
            bild.config(image="", text=f"Bild nicht lesbar: {e}", fg="white")
        status.set(f"{z['n']} gelabelt  ·  noch {len(offen) - z['i']}")
        q = db.execute("SELECT quelle FROM probe WHERE id=?", (offen[z["i"]][0],)).fetchone()[0]   # live: Suche laeuft parallel
        h = json.loads(q).get("text") if q else hinweis.get(offen[z["i"]][0])
        quelltext.set(f"Quellensuche: {h}" if h else "Quellensuche: (noch nicht abgefragt)")

    def label(k):
        if z["i"] >= len(offen):
            return
        i = offen[z["i"]][0]
        if k:
            db.execute("UPDATE probe SET label=?, ts=? WHERE id=?", (k, time.time(), i))
            db.commit()
            z["n"] += 1
            root.configure(bg=farbe[k])
            root.after(120, lambda: root.configure(bg="#1a202c"))
        z["verlauf"].append((i, k))
        z["i"] += 1
        zeigen()

    def zurueck():
        if not z["verlauf"]:
            return
        i, k = z["verlauf"].pop()
        if k:
            db.execute("UPDATE probe SET label=?, ts=NULL WHERE id=?", ("unsicher" if a.unsicher else None, i))
            db.commit()
            z["n"] -= 1
        z["i"] -= 1
        zeigen()

    for t, k in (("1", "mensch"), ("2", "ki"), ("3", "unsicher")):
        root.bind(t, lambda e, k=k: label(k))
    for t in ("s", "S"):
        root.bind(t, lambda e: label(None))
    for t in ("z", "Z"):
        root.bind(t, lambda e: zurueck())
    for t in ("q", "Q"):
        root.bind(t, lambda e: root.destroy())
    root.after(200, zeigen)
    root.lift()
    root.attributes("-topmost", True)
    root.after(500, lambda: root.attributes("-topmost", False))
    root.mainloop()
    db.close()


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0, 1.0
    p = k / n
    m = (p + z * z / (2 * n)) / (1 + z * z / n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, max(0.0, m - d), min(1.0, m + d)


def auswerten(a):
    db = db_oeffnen()
    band = {i: (n, g, f, s, x) for i, n, g, f, s, x in db.execute("SELECT * FROM band")}
    print("Stufe P(KI)    im Band  ohne Fotos  gelabelt  KI gemessen (95 %)        geschaetzt  unsicher")
    gem = {}
    for i, (lo, hi) in enumerate(STUFEN):
        rows = db.execute("SELECT label, p_ki FROM probe WHERE stufe=? AND label IS NOT NULL", (i,)).fetchall()
        ki = sum(1 for l, _ in rows if l == "ki")
        me = sum(1 for l, _ in rows if l == "mensch")
        un = sum(1 for l, _ in rows if l == "unsicher")
        n, g, f, s, x = band.get(i, (0, 1, 0, 0, 0))
        geprueft = max(1, g - x - s)
        n_rev = n * (1 - f / geprueft)              # Fotos kaemen nie ins Review
        p, plo, phi = wilson(ki, ki + me)
        schaetz = sum(pk for _, pk in rows) / len(rows) if rows else float("nan")
        gem[i] = (n_rev, p, plo, phi)
        print(f"{lo:.1f}-{min(1, hi):.1f}  {n:9d}  {n_rev:10.0f}  {len(rows):8d}  {p:6.0%} ({plo:4.0%}-{phi:4.0%})"
              f"        {schaetz:6.0%}   {un:5d}")
    ges_ki = sum(n * p for n, p, _, _ in gem.values())
    print(f"\nKI im Band (ohne Fotos), hochgerechnet: {ges_ki:.0f}")
    print("\nReview ab   Klicks   KI darin   Treffer/Klick   KI bleibt liegen")
    for t in SCHWELLEN:
        drin = [i for i, (lo, _) in enumerate(STUFEN) if lo >= t - 1e-9]
        kl = sum(gem[i][0] for i in drin)
        k = sum(gem[i][0] * gem[i][1] for i in drin)
        print(f"   {t:.1f}    {kl:7.0f}   {k:8.0f}   {k / kl if kl else 0:12.0%}   {ges_ki - k:10.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("schritt", choices=("ziehen", "quelle", "iqdb", "kuenstler", "merken", "upgrade_probe", "labeln", "auswerten"))
    ap.add_argument("--unsicher", action="store_true", help="labeln: die mit 'weiss nicht' markierten noch einmal "
                                                             "zeigen (die mit Quellen-Hinweis zuerst)")
    ap.add_argument("--max", type=int, default=100, help="hoechstens so viele neue SauceNAO-Abfragen")
    ap.add_argument("--je", type=int, default=60, help="Bilder je P(KI)-Stufe")
    a = ap.parse_args()
    {"ziehen": ziehen, "quelle": quelle, "iqdb": iqdb, "kuenstler": kuenstler, "merken": merken, "upgrade_probe": upgrade_probe, "labeln": labeln,
     "auswerten": auswerten}[a.schritt](a)


if __name__ == "__main__":
    main()

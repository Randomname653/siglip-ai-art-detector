r"""neue_ki_quellen.py — (01.12.2026) Zwei neue KI-Quellen fuer den Band-Kopf (User-OK 01.12.: "ja beides starten").

  --pixiv-ranking  Pixiv-Tagesranking NUR fuer KI-Werke (ranking.php?mode=daily_ai, seit 01.11.2022, ohne Login;
                   R-18 ist anonym ohnehin ausgeblendet). Phase 1 Verzeichnis aller Tage, Phase 2 Auswahl
                   (je Kuenstler hoechstens --je-kuenstler, Zufall ueber alle Tage), Phase 3 Download des 1200er-
                   Master-JPEGs (URL aus dem Vorschaubild abgeleitet: 1 Anfrage je Werk, 1/s).
  --novelai        HF deus-ex-machina/novelai-anime-v3-artist-comparison (15.000 NAI-v3-Bilder, 15.000
                   Kuenstlerstile), Datei fuer Datei aus dem HF-Cache gelesen.
Jugendschutz VOR dem Speichern (wie civitai.py): Pixiv-Flag "lo", Quell-Tags (schutz.gesperrt_tags/gesperrt_text),
WD EVA02 (schutz.gesperrt_wd + Figurenregel). Gesperrte werden nie gespeichert, im Manifest ohne Tags/Pfad.
Gespeichert im Telegram-Format (lange Kante <= 1280, JPEG q87 4:2:0) -> <DATASETS>/{pixiv_ki_ranking,novelai_v3}/.

    python neue_ki_quellen.py --pixiv-ranking [--modus daily_ai|daily_r18_ai|daily|daily_r18] [--max 5000]
                              [--je-kuenstler 30]     (r18-Modi brauchen <DETEKTOR_SCHLUESSEL>/pixiv_cookie.txt)
    python neue_ki_quellen.py --novelai
"""
import argparse
import collections
import datetime as dt
import io
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import schutz                                    # noqa: E402
from pfade import DATASETS, SCHLUESSEL           # noqa: E402

PX = f"{DATASETS}/pixiv_ki_ranking"
# 01.12. (User: "wir brauchen auch r18"): Modus -> (Ordner, erster Tag, letzter Tag, Login noetig)
# Menschen-Gegenstueck aus derselben Plattform: Rankings VOR 08/2022 (vor der KI-Aera) -> sonst lernt der Kopf
# "Pixiv-Look/explizit = KI".
MODI = {
    "daily_ai": (PX, dt.date(2022, 11, 1), None, False),
    "daily_r18_ai": (f"{DATASETS}/pixiv_ki_ranking_r18", dt.date(2022, 11, 1), None, True),
    "daily": (f"{DATASETS}/pixiv_mensch_ranking", dt.date(2018, 1, 1), dt.date(2022, 7, 31), False),
    "daily_r18": (f"{DATASETS}/pixiv_mensch_ranking_r18", dt.date(2018, 1, 1), dt.date(2022, 7, 31), True),
}
COOKIE = os.path.join(SCHLUESSEL, "pixiv_cookie.txt")
NAI = f"{DATASETS}/novelai_v3"
H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Referer": "https://www.pixiv.net/"}


def telegram_bytes(im):
    from PIL import Image
    w, h = im.size
    if max(w, h) > 1280:
        f = 1280 / max(w, h)
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=87, subsampling=2)
    return buf.getvalue()


def wd_pruefen(im):
    """-> (gesperrt: bool, rating)"""
    from imgutils.tagging import get_wd14_tags
    from tg_labels import FIGUR_SCHWELLE
    r, g, ch = get_wd14_tags(im, model_name="EVA02_Large", general_threshold=schutz.SCHWELLE,
                             character_threshold=FIGUR_SCHWELLE)
    rating = max(r, key=r.get)
    fig = schutz.gesperrt_text(" ".join(ch).replace("_", " ")) if schutz.figurenregel_gilt(rating) else []
    return bool(schutz.gesperrt_wd(g, r) or fig), rating


# ---------------------------------------------------------------- Pixiv-KI-Ranking
def verzeichnis(s, modus):
    ordner, d, ende, _ = MODI[modus]
    ende = ende or dt.date.today() - dt.timedelta(days=1)
    datei = f"{ordner}/ranking.jsonl"
    fertig = set()
    if os.path.exists(datei):
        fertig = {json.loads(z)["tag"] for z in open(datei, encoding="utf-8")}
    n = 0
    with open(datei, "a", encoding="utf-8") as fh:
        while d <= ende:
            tag = d.strftime("%Y%m%d")
            d += dt.timedelta(days=1)
            if tag in fertig:
                continue
            for versuch in range(3):
                try:
                    r = s.get("https://www.pixiv.net/ranking.php", params=dict(mode=modus, format="json", date=tag,
                                                                              **({} if "ai" in modus else
                                                                                 {"content": "illust"})),
                              timeout=20)
                    j = r.json() if r.status_code == 200 else {}
                    break
                except Exception:
                    time.sleep(30)
            else:
                j = None
            if j is None:
                continue
            werke = [dict(pid=c["illust_id"], uid=c.get("user_id"), url=c.get("url"), tags=c.get("tags") or [],
                          lo=bool((c.get("illust_content_type") or {}).get("lo")),
                          sexual=(c.get("illust_content_type") or {}).get("sexual"), w=c.get("width"),
                          h=c.get("height"), seiten=c.get("illust_page_count"), typ=c.get("illust_type"),
                          maskiert=bool(c.get("is_masked")))
                     for c in j.get("contents", [])]
            fh.write(json.dumps(dict(tag=tag, werke=werke), ensure_ascii=False) + "\n")
            n += 1
            if n % 50 == 0:
                fh.flush()
                print(f"  Ranking {tag}: {n} Tage neu", flush=True)
            time.sleep(1.0)
    alle = {}
    for z in open(datei, encoding="utf-8"):
        for w in json.loads(z)["werke"]:
            alle.setdefault(w["pid"], w)
    print(f"Verzeichnis {modus}: {len(alle)} verschiedene Werke, {len({w['uid'] for w in alle.values()})} Kuenstler",
          flush=True)
    return alle


def pixiv_ranking(maxn, je_k, modus="daily_ai"):
    import requests
    from PIL import Image
    ordner, _, _, login = MODI[modus]
    os.makedirs(f"{ordner}/bilder", exist_ok=True)
    s = requests.Session()
    s.headers.update(H)
    if login:
        if not os.path.exists(COOKIE):
            print(f"STOP: {modus} braucht den Pixiv-Login-Cookie in {COOKIE}", flush=True)
            return
        s.cookies.set("PHPSESSID", open(COOKIE, encoding="utf-8").read().strip(), domain=".pixiv.net")
    alle = verzeichnis(s, modus)
    if login and not alle:
        print("STOP: Ranking leer — Cookie ungueltig oder R-18-Anzeige im Konto aus?", flush=True)
        return
    mf = f"{ordner}/manifest.jsonl"
    schon = {}
    if os.path.exists(mf):
        for z in open(mf, encoding="utf-8"):
            e = json.loads(z)
            schon[e["pid"]] = e
    je_u = collections.Counter(e["uid"] for e in schon.values() if e.get("datei"))
    # nur Einzelillustrationen (kein Manga, keine Ugoira), nichts Maskiertes
    kand = [w for w in alle.values() if w["pid"] not in schon and str(w.get("typ")) == "0" and not w.get("maskiert")]
    random.Random(0).shuffle(kand)
    gespeichert = sum(1 for e in schon.values() if e.get("datei"))
    z = collections.Counter()
    print(f"Download: {gespeichert} schon da, Ziel {maxn}", flush=True)
    with open(mf, "a", encoding="utf-8") as fh:
        for w in kand:
            if gespeichert >= maxn:
                break
            if je_u[w["uid"]] >= je_k:
                continue
            e = dict(pid=w["pid"], uid=w["uid"])
            if w["lo"] or schutz.gesperrt_tags(w["tags"]) or schutz.gesperrt_text(" ".join(w["tags"])):
                e["grund"] = "gesperrt"                         # nie laden
            else:
                url = re.sub(r"/c/\d+x\d+(_\d+)?(_[a-z0-9]+)?/", "/", w["url"] or "")
                url = url.replace("/custom-thumb/", "/img-master/").replace("_custom1200", "_master1200") \
                    .replace("_square1200", "_master1200")
                try:
                    r = s.get(url, timeout=30)
                    if r.status_code != 200:
                        e["grund"] = f"http {r.status_code}"
                    else:
                        im = Image.open(io.BytesIO(r.content)).convert("RGB")
                        if max(im.size) < 512:
                            e["grund"] = "zu klein"
                        else:
                            gesp, rating = wd_pruefen(im)
                            if gesp:
                                e["grund"] = "gesperrt"
                            else:
                                pfad = f"{ordner}/bilder/{w['pid']}.jpg"
                                with open(pfad, "wb") as f:
                                    f.write(telegram_bytes(im))
                                e.update(datei=pfad, rating=rating, sexual=w["sexual"])
                                gespeichert += 1
                                je_u[w["uid"]] += 1
                except Exception as ex:
                    e["grund"] = f"fehler {type(ex).__name__}"
                time.sleep(1.0)
            z[e.get("grund", "ok")] += 1
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
            if sum(z.values()) % 200 == 0:
                fh.flush()
                print(f"  {gespeichert}/{maxn} gespeichert  {dict(z)}", flush=True)
    print(f"FERTIG pixiv-ranking {modus}: {gespeichert} Bilder, {dict(z)}", flush=True)


# ---------------------------------------------------------------- NovelAI v3 (HF)
def novelai():
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image
    rid = "deus-ex-machina/novelai-anime-v3-artist-comparison"
    os.makedirs(f"{NAI}/bilder", exist_ok=True)
    mf = f"{NAI}/manifest.jsonl"
    schon = set()
    if os.path.exists(mf):
        schon = {json.loads(z)["quelle"] for z in open(mf, encoding="utf-8")}
    fs = [f for f in HfApi().list_repo_files(rid, repo_type="dataset") if f.lower().endswith(".jpg")]
    fs = [f for f in fs if f not in schon]
    print(f"NovelAI v3: {len(fs)} Dateien offen", flush=True)
    z, n = collections.Counter(), len(schon)
    with open(mf, "a", encoding="utf-8") as fh:
        for i, f in enumerate(fs, 1):
            e = dict(quelle=f)
            try:
                lokal = hf_hub_download(rid, f, repo_type="dataset")
                with open(lokal, "rb") as q:
                    roh = q.read()
                try:                                     # HF-Cache-Kopie nicht stehen lassen (Schutz: nie speichern)
                    os.remove(os.path.realpath(lokal))
                    os.remove(lokal)
                except OSError:
                    pass
                im = Image.open(io.BytesIO(roh)).convert("RGB")
                gesp, rating = wd_pruefen(im)
                if gesp:
                    e["grund"] = "gesperrt"
                else:
                    n += 1
                    pfad = f"{NAI}/bilder/{n:05d}.jpg"
                    with open(pfad, "wb") as out:
                        out.write(telegram_bytes(im))
                    e.update(datei=pfad, rating=rating, w=im.size[0], h=im.size[1])
            except Exception as ex:
                e["grund"] = f"fehler {type(ex).__name__}"
            z[e.get("grund", "ok")] += 1
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                fh.flush()
                print(f"  {i}/{len(fs)}  {dict(z)}", flush=True)
    print(f"FERTIG novelai: {dict(z)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixiv-ranking", action="store_true")
    ap.add_argument("--novelai", action="store_true")
    ap.add_argument("--max", type=int, default=5000)
    ap.add_argument("--je-kuenstler", type=int, default=30)
    ap.add_argument("--modus", default="daily_ai", choices=sorted(MODI))
    a = ap.parse_args()
    if a.pixiv_ranking:
        pixiv_ranking(a.max, a.je_kuenstler, a.modus)
    if a.novelai:
        novelai()


if __name__ == "__main__":
    main()

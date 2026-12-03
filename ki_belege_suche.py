r"""ki_belege_suche.py — (01.12.2026) Mehr KI-Belege ausserhalb des Bands (User-Wunsch: alle Kanaele, alle Quellen).

Befund 01.12.: 497 Pixiv-KI-Belege hoben den Band-Kopf auf den Klicks von 0,71 auf 0,82 — die Menge/Vielfalt der
KI-Seite ist der Engpass. Zwei Laeufe, beide nur Netz/CPU, beide fortsetzbar (Ergebnisse im Cache von imagesort):

  --pixiv-namen  Pixiv-Werk-IDs aus Dateinamen in ALLEN Kanaelen -> pixiv_werk_info (aiType 2 = vom Kuenstler
                 als KI gekennzeichnet). ~13.500 IDs, 1 s je ID.
  --bildsuche    Danbooru-Bildsuche (wie quellen-vorab) + Anreicherung (Pixiv-aiType, e621, Gelbooru, DA, ...)
                 auf Bildern, die nie gesucht wurden, in dieser Reihenfolge:
                   1. knapp unter dem Band: p8sx 0,3..0,5, hoechster Score zuerst (KI, die p8sx verpasst)
                   2. Auto-Quarantaene (def_ai), niedrigster p8sx zuerst (KI-Belege + menschliche Fehlalarme)
                 Telegram-Posts vor 08/2022 werden uebersprungen (sind ohnehin Mensch).

Ausgabe: <DATASETS>/ki_belege/{pixiv_namen,bildsuche}.jsonl (eine Zeile je Bild: pfad, urteil, quelle).
WD-Schutz kommt erst bei der Uebernahme ins Training (wie band_pixiv_test.py) — Treffer werden nie gezeigt.

    python ki_belege_suche.py --pixiv-namen
    python ki_belege_suche.py --bildsuche [--max N]
    python ki_belege_suche.py --bericht
"""
import argparse
import collections
import json
import os
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pfade import DATASETS, PROJEKT              # noqa: E402

sys.path.insert(0, PROJEKT)
KANAELE = os.path.join(PROJEKT, "Kanaele")
AUS = f"{DATASETS}/ki_belege"


def ki_quelle(I, tr):
    """(urteil, quelle) wie anreichern_band.bericht."""
    kurz = I.quelle_urteil(tr)[0]
    if kurz != "ki_beleg":
        return kurz, None
    gut = [r for r in tr if r.get("similarity", 0) >= I.SAUCENAO_TRUST_SIMILARITY]
    q = ("pixiv" if any(r.get("pixiv_ai") == 2 for r in gut) else
         next((r["ki_quelle"] for r in gut if r.get("ki_quelle") and r.get("ai_verdict") in ("ai", "mixed")),
              "danbooru"))
    return kurz, q


def pixiv_namen(I):
    os.makedirs(AUS, exist_ok=True)
    datei = f"{AUS}/pixiv_namen.jsonl"
    fertig = set()
    if os.path.exists(datei):
        fertig = {json.loads(z)["pfad"] for z in open(datei, encoding="utf-8")}
    je_id = collections.defaultdict(list)
    for d, _, fs in os.walk(KANAELE):
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".jxl")):
                pid = I.pixiv_id_aus_name(f)
                p = os.path.join(d, f)
                if pid and p not in fertig:
                    je_id[pid].append(p)
    print(f"Pixiv-IDs offen: {len(je_id)} ({sum(map(len, je_id.values()))} Dateien)", flush=True)
    z, t0 = collections.Counter(), time.time()
    with open(datei, "a", encoding="utf-8") as fh:
        for n, (pid, pfade) in enumerate(sorted(je_id.items()), 1):
            info = I.pixiv_werk_info(pid)
            if info is None:
                z["netzfehler"] += 1
                if z["netzfehler"] % 20 == 0:
                    time.sleep(60)
                continue
            u = "ki" if info["ai"] == 2 else ("ohne_ki" if info["ai"] == 1 else info["status"])
            z[u] += 1
            for p in pfade:
                fh.write(json.dumps(dict(pfad=p, pid=pid, urteil=u, datum=info["datum"]), ensure_ascii=False) + "\n")
            if n % 250 == 0:
                fh.flush()
                print(f"  {n}/{len(je_id)}  {dict(z)}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
    print(f"FERTIG pixiv-namen: {dict(z)}", flush=True)


def pool(I):
    c = sqlite3.connect(f"file:{I.CACHE_DB_PATH}?mode=ro", uri=True)
    rows = c.execute("SELECT path, score FROM ai_scores WHERE model_name=? AND path >= ? AND path < ?",
                     (I.AI_MODELS_T1[0][0], KANAELE.replace(os.sep, "/"), KANAELE.replace(os.sep, "/") + "\U0010ffff")).fetchall()
    gesucht = set()
    for t in ("iqdb_lookup", "source_lookup"):
        gesucht |= {os.path.normcase(os.path.normpath(p)) for (p,) in c.execute(f"SELECT path FROM {t}")}
    c.close()
    unter, quar = [], []
    for p, s in rows:
        if os.path.normcase(os.path.normpath(p)) in gesucht or "_thumb." in p.lower():
            continue
        pd = I.telegram_post_date(p)
        if pd is not None and pd < I.AI_ERA_CUTOFF:
            continue
        if "_ai_quarantine" in p:
            if s >= I.P8SX_AUTO:
                quar.append((s, p))
        elif 0.3 <= s < I.P8SX_HIGH:
            unter.append((s, p))
    unter.sort(reverse=True)
    quar.sort()
    return [("unter_band", s, p) for s, p in unter] + [("quarantaene", s, p) for s, p in quar]


def bildsuche(I, maxn, pause, teil="0/1"):
    if not I._danbooru_auth():
        print("STOP: kein Danbooru-Schluessel")
        return
    os.makedirs(AUS, exist_ok=True)
    P = pool(I)
    if maxn:
        P = P[:maxn]
    k, m = map(int, teil.split("/"))                # 01.12.: mehrere Prozesse parallel, je einer jedes m-te Bild
    P = P[k::m]
    print(f"Bildsuche: {len(P)} Bilder ({dict(collections.Counter(t for t, _, _ in P))}), ~{pause + 2:.0f} s/Bild",
          flush=True)
    icache, scache = I.IqdbCache(), I.SourceCache()
    z, fehler, t0 = collections.Counter(), 0, time.time()
    try:
        with open(f"{AUS}/bildsuche{'' if m == 1 else f'_{k}'}.jsonl", "a", encoding="utf-8") as fh:
            for n, (topf, s, p) in enumerate(P, 1):
                if not os.path.exists(p):
                    continue
                res = I.lookup_source_danbooru(p, cache=icache)
                if I.DANBOORU_BLOCKIERT:
                    print(f"  {n}: STOP — Danbooru zeigt die Cloudflare-Pruefung. Spaeter neu starten (fortsetzbar).",
                          flush=True)
                    break
                if res.get("error"):
                    fehler += 1
                    print(f"  {n}: Fehler {res['error']} ({fehler} in Folge)", flush=True)
                    if fehler >= 5:
                        print("  STOP: Danbooru antwortet nicht", flush=True)
                        break
                    time.sleep(60)
                    continue
                fehler = 0
                try:
                    tr = I.quelle_aus_cache(p, icache, scache, anreichern=True) or []
                except Exception as ex:
                    print(f"  Anreicherung {type(ex).__name__}: {os.path.basename(p)}", flush=True)
                    tr = res["results"]
                kurz, q = ki_quelle(I, tr)
                z[f"{topf}:{kurz if not q else 'ki_beleg:' + q}"] += 1
                fh.write(json.dumps(dict(pfad=p, topf=topf, p8sx=s, urteil=kurz, quelle=q), ensure_ascii=False) + "\n")
                if n % 100 == 0:
                    fh.flush()
                    ki = sum(v for k, v in z.items() if "ki_beleg" in k)
                    print(f"  {n}/{len(P)}  KI-Belege {ki}  ({(time.time() - t0) / 60:.0f} min)", flush=True)
                time.sleep(pause)
    finally:
        icache.close()
        scache.close()
    print(f"FERTIG bildsuche: {dict(z)}", flush=True)


def bericht():
    import glob
    for name in ("pixiv_namen", "bildsuche"):
        E = [json.loads(z) for f in glob.glob(f"{AUS}/{name}*.jsonl") for z in open(f, encoding="utf-8")]
        if not E:
            continue
        k = "topf" if name == "bildsuche" else None
        z = collections.Counter((e.get(k, "") + ":" if k else "") + (e["urteil"] + (":" + e["quelle"] if e.get("quelle") else ""))
                                for e in E)
        print(f"{name}: {len(E)} Bilder")
        for a, b in z.most_common():
            print(f"  {b:7d}  {a}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pixiv-namen", action="store_true")
    ap.add_argument("--bildsuche", action="store_true")
    ap.add_argument("--bericht", action="store_true")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--teil", default="0/1", help="k/m: nur jedes m-te Bild ab k (parallele Prozesse)")
    a = ap.parse_args()
    if a.bericht:
        return bericht()
    import imagesort as I
    if a.pixiv_namen:
        pixiv_namen(I)
    if a.bildsuche:
        bildsuche(I, a.max, a.pause, a.teil)


if __name__ == "__main__":
    main()

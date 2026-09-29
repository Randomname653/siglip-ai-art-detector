r"""sort_gold_dubletten.py — duplicates in the gold set: group reposts (32x32 pixel thumbnails, fp_kategorien.py),
report distinct images and how consistently the owner labelled the same picture twice (a ceiling for any model).
Writes daten/sort_gold_gruppen.json {path: group representative}.

    python sort_gold_dubletten.py
"""
import collections
import json
import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_kategorien import daumen, gruppiere      # noqa: E402
from lesen import DATEN                          # noqa: E402


def main():
    c = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    rows = c.execute("SELECT path, label FROM gold ORDER BY path").fetchall()
    pfade = [p for p, _ in rows]
    lab = dict(rows)
    with ThreadPoolExecutor(12) as ex:
        gruppe = gruppiere(pfade, list(ex.map(daumen, pfade)))
    json.dump(gruppe, open(os.path.join(DATEN, "sort_gold_gruppen.json"), "w", encoding="utf-8"))
    g = collections.defaultdict(list)
    for p in pfade:
        g[gruppe[p]].append(lab[p])
    mehrfach = {k: v for k, v in g.items() if len(v) > 1}
    uneinig = {k: v for k, v in mehrfach.items() if len(set(v)) > 1}
    print(f"{len(pfade)} gelabelte Posts = {len(g)} verschiedene Bilder; {len(mehrfach)} Bilder kamen mehrfach vor "
          f"({sum(len(v) for v in mehrfach.values())} Posts)")
    print(f"davon gleich gelabelt: {len(mehrfach) - len(uneinig)}, unterschiedlich: {len(uneinig)}")
    for k, v in list(uneinig.items())[:15]:
        print(f"   {os.path.basename(k)}: {v}")
    print("verschiedene Bilder je Label (Mehrheit):", collections.Counter(
        collections.Counter(v).most_common(1)[0][0] for v in g.values()))


if __name__ == "__main__":
    main()

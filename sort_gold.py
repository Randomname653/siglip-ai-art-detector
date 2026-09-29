r"""sort_gold.py — the owner labels a gold-standard set for the sfw / sketchy / nsfw sorter.

Shows one image at a time, large. Keys: 1 = sfw, 2 = sketchy, 3 = nsfw, S = skip, Z = undo last, Q = quit
(everything labelled so far is saved immediately). Nothing is moved, nothing is written into the images; labels go
into daten/sort_gold.db (table gold: path, label, ts). Resumable: already labelled images are not shown again.

Sample: stratified over the subfolders sfw / sketchy / nsfw of the given folder (an automatically sorted
collection), so that all classes and many borderline cases appear; random order, fixed seed.

    python sort_gold.py "<folder with sfw/sketchy/nsfw>" [--n 400]
"""
import argparse
import os
import random
import sqlite3
import sys
import time
import tkinter as tk

from PIL import Image, ImageTk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lesen import DATEN                          # noqa: E402

KL = ("sfw", "sketchy", "nsfw")
FARBE = {"sfw": "#2f855a", "sketchy": "#c05621", "nsfw": "#c53030"}
ENDUNGEN = (".jpg", ".jpeg", ".png", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ordner", nargs="?", default="")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--liste", default="", help="feste Bilderliste (eine Datei je Zeile, z. B. von sort_aktiv.py)")
    ap.add_argument("--tabelle", default="gold", help="Tabelle in sort_gold.db (Runde 2: gold2)")
    a = ap.parse_args()
    T = a.tabelle
    db = sqlite3.connect(os.path.join(DATEN, "sort_gold.db"))
    db.execute(f"CREATE TABLE IF NOT EXISTS {T} (path TEXT PRIMARY KEY, label TEXT NOT NULL, ts REAL NOT NULL)")
    fertig = {p for (p,) in db.execute(f"SELECT path FROM {T}")}
    rng = random.Random(29)
    auswahl = []
    if a.liste:
        auswahl = [z.strip() for z in open(a.liste, encoding="utf-8") if z.strip()]
        a.n = len(auswahl)
    for k in (() if a.liste else KL):
        d = os.path.join(a.ordner, k)
        dateien = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(d) for f in fs
                         if f.lower().endswith(ENDUNGEN) and "_thumb" not in f and "_ai_quarantine" not in dp)
        auswahl += rng.sample(dateien, min(len(dateien), a.n // 3 + 1))
    if not a.liste:
        rng.shuffle(auswahl)
    auswahl = [p for p in auswahl if p not in fertig][: max(0, a.n - len(fertig))]
    print(f"{len(fertig)} schon gelabelt, {len(auswahl)} offen", flush=True)
    if not auswahl:
        return

    root = tk.Tk()
    root.title("Goldstandard sfw / sketchy / nsfw")
    root.configure(bg="#1a202c")
    root.geometry("1200x950")
    bild = tk.Label(root, bg="#0a0e14")
    bild.pack(expand=True, fill="both", padx=10, pady=10)
    status = tk.StringVar()
    tk.Label(root, textvariable=status, bg="#1a202c", fg="#e2e8f0", font=("Segoe UI", 13)).pack(pady=4)
    tk.Label(root, text="1 = sfw     2 = sketchy     3 = nsfw     S = überspringen     Z = zurück     Q = beenden",
             bg="#1a202c", fg="#a0aec0", font=("Segoe UI", 11)).pack(pady=(0, 10))
    zustand = {"i": 0, "verlauf": []}

    def zeigen():
        if zustand["i"] >= len(auswahl):
            status.set("Fertig — danke! Fenster kann geschlossen werden.")
            bild.config(image="", text="")
            return
        p = auswahl[zustand["i"]]
        try:
            im = Image.open(p).convert("RGB")
            im.thumbnail((max(200, root.winfo_width() - 40), max(200, root.winfo_height() - 120)))
            ph = ImageTk.PhotoImage(im)
            bild.config(image=ph, text="")
            bild.image = ph
        except Exception as e:
            bild.config(image="", text=f"Bild nicht lesbar: {e}", fg="white")
        n = len(fertig) + len([v for v in zustand["verlauf"] if v[1]])
        status.set(f"{n} gelabelt  ·  noch {len(auswahl) - zustand['i']}")

    def label(k):
        if zustand["i"] >= len(auswahl):
            return
        p = auswahl[zustand["i"]]
        if k:
            db.execute(f"INSERT OR REPLACE INTO {T} VALUES (?, ?, ?)", (p, k, time.time()))
            db.commit()
            root.configure(bg=FARBE[k])
            root.after(120, lambda: root.configure(bg="#1a202c"))
        zustand["verlauf"].append((p, k))
        zustand["i"] += 1
        zeigen()

    def zurueck():
        if not zustand["verlauf"]:
            return
        p, k = zustand["verlauf"].pop()
        if k:
            db.execute(f"DELETE FROM {T} WHERE path=?", (p,))
            db.commit()
        zustand["i"] -= 1
        zeigen()

    for t, k in (("1", "sfw"), ("2", "sketchy"), ("3", "nsfw")):
        root.bind(t, lambda e, k=k: label(k))
    for t in ("s", "S"):
        root.bind(t, lambda e: label(None))
    for t in ("z", "Z"):
        root.bind(t, lambda e: zurueck())
    for t in ("q", "Q"):
        root.bind(t, lambda e: root.destroy())
    root.after(200, zeigen)
    root.mainloop()
    db.close()


if __name__ == "__main__":
    main()

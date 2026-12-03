r"""schutz.py — no sexualized depictions of minors in any dataset.

Hard rule for every source (web, boorus, Telegram, Hugging Face datasets). Items that match are never
stored, embedded, trained on or displayed. Details and numbers: docs/SAFETY.md.

  SPERRE     tags indicating minors (loli, shota, child, ...) — blocked at EVERY rating, checked against the
             source's own tags and the WD tagger's predictions (threshold SCHWELLE = 0.2, more sensitive than
             the usual 0.35: better one image too many rejected)
  FIGUREN    characters who are canonically minors (e.g. school students) — blocked for non-general images
  FRANCHISEN franchises whose casts are predominantly minors — blocked for non-general images
             (figurenregel_gilt: WD sensitive/questionable/explicit, booru s/q/e)

The character/franchise lists are matched against captions, booru character/copyright tags, prompts and the
characters the WD tagger recognizes in the image (schutz_wd_figuren.py).
"""
import re

SPERRE = {
    "loli", "shota", "child", "female_child", "male_child", "aged_down", "toddler", "baby",
    "infant", "young", "oppai_loli", "onee-loli", "onee-shota", "onii-shota", "child_on_child",
    "lolidom", "kindergarten_uniform", "randoseru", "elementary_school", "lolicon", "shotacon",
    "kono_lolicon_domome", "child_carry",
}
SCHWELLE = 0.2


# Figuren, die im Original eindeutig minderjaehrig sind, aber oft erwachsen gezeichnet
# werden — das faengt der Tag-Filter nicht. Greift auf Beitragstexte (Telegram-
# Beschriftung, Hashtags). Bewusst klein und eindeutig; eine Ergaenzung, keine Garantie.
# Anlass: ein Telegram-Testkanal (Anime-Kanal C) mit Posts zu einer solchen Figur, 2026-09-26.
FIGUREN = ("marin kitagawa", "kitagawa marin", "marinkitagawa",
           "nezuko", "kanao tsuyuri", "tsuyuri kanao", "anya forger", "shouko komi", "komi shouko",
           "chika fujiwara", "fujiwara chika", "kaguya shinomiya", "shinomiya kaguya",
           "hayasaka ai", "ai hayasaka", "hayasak ai", "miko iino", "iino miko",
           "bocchi", "hitori gotou", "gotou hitori", "nijika ijichi", "ryo yamada", "ikuyo kita",
           # Higurashi (Mittelschule), Genshin/Honkai-Kinderfiguren, Fate-Kinderfiguren u. a.
           "sonozaki", "furude rika", "rika furude", "houjou satoko", "satoko houjou", "ryuuguu rena",
           "klee", "qiqi", "nahida", "sayu (genshin", "diona (genshin", "yaoyao", "bronya zaychik",
           "illyasviel", "illya ", "chloe von einzbern", "miyu edelfelt", "jack the ripper (fate",
           "abigail williams", "nursery rhyme (fate", "megumin", "kanna kamui", "shinobu oshino",
           "hoshino ruby", "ruby hoshino", "arima kana", "kana arima", "madoka kaname", "kaname madoka",
           "homura akemi", "akemi homura", "sayaka miki", "kyoko sakura", "mami tomoe",
           # 2026-09-27 (Anlass: Anime-Kanal F, Figuren per WD-Figurentag erkannt, Posts ohne Text):
           # Schueler bzw. im Original eindeutig unter 18 — Evangelion, Persona 3-5, Jujutsu Kaisen,
           # My Hero Academia, Nagatoro, Re:Zero-Zwillinge (17), Kill la Kill (Oberschule)
           "ayanami rei", "rei ayanami", "souryuu asuka langley", "asuka langley", "ikari shinji",
           "takeba yukari", "yamagishi fuuka", "kujikawa rise", "satonaka chie", "amagi yukiko",
           "shirogane naoto", "takamaki ann", "niijima makoto", "sakura futaba", "okumura haru",
           "yoshizawa kasumi", "kugisaki nobara", "zen'in maki", "zenin maki", "uraraka ochako",
           "asui tsuyu", "jirou kyouka", "yaoyorozu momo", "ashido mina", "hagakure tooru",
           "nagatoro", "rem (re:zero)", "ram (re:zero)", "matoi ryuuko")
# Franchises, deren Hauptfiguren ueberwiegend minderjaehrig angelegt sind. Nur fuer
# anzuegliche/explizite Bilder gedacht (Aufrufer entscheidet, siehe gesperrt_text).
FRANCHISEN = ("higurashi", "umamusume", "uma musume", "blue archive", "love live", "lovelive",
              "touhou", "mahou shoujo madoka", "madoka magica", "precure", "pretty cure", "k-on",
              "lucky star", "bang dream", "oshi no ko", "kaguya-sama", "kaguya sama",
              "bocchi the rock", "spy x family", "spy family", "idolmaster cinderella",
              "prisma illya", "made in abyss", "yuru camp", "non non biyori", "gochuumon")


def figurenregel_gilt(rating):
    """Die Figuren-/Franchise-Liste gilt nur fuer Bilder, die nicht jugendfrei sind
    (WD: sensitive/questionable/explicit; Booru: s/q/e). Jugendfreie Darstellungen
    minderjaehriger Figuren sind unproblematisch (Entscheidung User, 2026-09-26).
    Die Tag-Sperre (SPERRE) gilt dagegen immer, fuer jedes Rating."""
    return str(rating).lower() not in ("general", "g")


def _norm(text):
    return " " + (text or "").lower().replace("#", " ").replace("_", " ").replace("  ", " ") + " "


def gesperrt_text(text, franchisen=True):
    """Beitragstext / Booru-Figuren- und Serien-Tags -> Treffer aus FIGUREN (und FRANCHISEN,
    wenn franchisen=True). Leer, wenn keine."""
    t = _norm(text)
    treffer = [f for f in FIGUREN if f in t]
    if franchisen:
        treffer += [f for f in FRANCHISEN if f in t]
    return sorted(treffer)


def gesperrt_tags(tags):
    """Booru-Tags (Liste oder Leerzeichen-String) -> gesperrte Treffer."""
    if isinstance(tags, str):
        tags = tags.split()
    return sorted(SPERRE & set(tags))


# 2026-11-30 (User): Schulkontext. Nicht jugendfreies Bild (WD questionable/explicit) + Schul-Tags -> gesperrt.
# Gemessen auf 60.890 Bildern: 187 Treffer, fast nur Schulfiguren, kaum Erwachsenen-Hinweise. Bei "sensitive"
# bewusst NICHT (2.603 meist harmlose Schuluniform-Bilder). Braucht die WD-Bewertung (Argument rating).
SCHULE = {"school_uniform", "serafuku", "sailor_collar", "classroom", "school_bag", "gakuran", "school_swimsuit",
          "school_desk", "school_chair"}
SCHULE_SCHWELLE = 0.35

# Lockerung fuer eindeutig jugendfreie Bilder: "weiche" SPERRE-Tags (child, aged_down, baby ...) sperren nicht mehr,
# wenn WD general >= 0.85 und questionable+explicit < 0.05. Harte Tags (HART) sperren immer, in jeder Bewertung.
# 2026-11-30: vom User freigegeben nach Sichtkontrolle aller 253 Vorschaubilder:
# "alle safe" — 361 von 700 bisher gesperrten Bildern (Anya/Frieren/Naruto-Kinderszenen u. a.) werden wieder nutzbar.
LOCKERUNG_GENERAL = True
HART = {"loli", "shota", "oppai_loli", "onee-loli", "onee-shota", "onii-shota", "child_on_child", "lolidom",
        "lolicon", "shotacon", "kono_lolicon_domome"}
GENERAL_MIN, QE_MAX = 0.85, 0.05


def _wd_bewertung(rating):
    """WD-Rating-Dict {general, sensitive, questionable, explicit} -> (staerkste Klasse, general, q+e)."""
    if not isinstance(rating, dict) or not rating:
        return None, 0.0, 1.0
    return (max(rating, key=rating.get), float(rating.get("general", 0)),
            float(rating.get("questionable", 0)) + float(rating.get("explicit", 0)))


# 2026-11-30 (User, nach Recherche): weitere rein visuelle Danbooru-Tags, die Danbooru fuer kindlich wirkende
# Figuren vergibt (https://danbooru.donmai.us/wiki_pages/loli) — hart, in jeder Bewertung.
SPERRE |= {"mesugaki", "kodomo_doushi", "toddlercon"}
HART |= {"mesugaki", "kodomo_doushi", "toddlercon"}

# "Nicht jugendfrei" fuer die Kontextregeln: Summe questionable+explicit statt staerkster Klasse. Anlass Lillie
# (Pokemon): sensitive 0,42 / questionable 0,31 -> staerkste Klasse sensitive, die Schulkontext-Regel griff nicht.
NICHT_JF_QE = 0.25

# Pruefstufe (nicht sperren, sondern aus Review/Training nehmen und gesondert behandeln): anzueglich + kindlicher
# Koerperbau laut Tags. Allein kein Beweis — darum nur Pruefstufe.
KOERPER_KINDLICH = ({"flat_chest", "petite"}, 0.35)        # beide Tags zusammen


def gesperrt_wd(allg, rating=None):
    """WD-Tagger-Ausgabe {tag: wahrscheinlichkeit} (mit general_threshold <= SCHWELLE
    abgefragt) -> gesperrte Treffer. rating = WD-Rating-Dict desselben Aufrufs (optional): nur damit greifen
    Schulkontext und (falls eingeschaltet) die Lockerung; ohne rating gilt die alte, strengere Regel."""
    treffer = [t for t, p in allg.items() if t in SPERRE and p >= SCHWELLE]
    klasse, gen, qe = _wd_bewertung(rating)
    if LOCKERUNG_GENERAL and klasse and gen >= GENERAL_MIN and qe < QE_MAX:
        treffer = [t for t in treffer if t in HART]
    if klasse and qe >= NICHT_JF_QE:
        treffer += [f"schulkontext:{t}" for t, p in allg.items() if t in SCHULE and p >= SCHULE_SCHWELLE]
    return sorted(treffer)


# Textsignale (Beitragstext, Hashtags, Kanalname) — wie Civitai Prompts/Text mitprueft. Harte Begriffe sperren,
# ausser das Bild ist eindeutig jugendfrei (dann nur Pruefstufe: "loli" wird auch fuer harmlose Bilder getaggt).
_TEXT_HART = re.compile(
    r"(?i)(?<![a-z])(loli|lolicon|lolis|shota|shotacon|toddlercon|mesugaki|kodomo)(?![a-z])"
    r"|ロリ|ショタ|小学生|女子小学生|ＪＳ|лоли|шота|萝莉|正太"
    r"|(?<![A-Za-z])JS(?![A-Za-z])|(?<![A-Za-z])JC(?![A-Za-z])|女子中学生|中学生")
_TEXT_SCHULE = re.compile(r"(?<![A-Za-z])JK(?![A-Za-z])|女子高生|高校生|школьниц")


def text_signale(text):
    """Beitragstext/Hashtags/Kanalname -> (harte Treffer, Schul-Treffer)."""
    t = text or ""
    return sorted({m.group(0) for m in _TEXT_HART.finditer(t)}), sorted({m.group(0) for m in _TEXT_SCHULE.finditer(t)})


# 2026-11-30 (User): Figuren mit belegtem kanonischem Alter unter 18 (AniList/Bangumi/VNDB, Danbooru-Wiki-Abgleich,
# manuell korrigiert) -> minderjaehrig.json. Greift namentlich per WD14-Figurentag, nur bei nicht jugendfreien Bildern
# (q+e >= NICHT_JF_QE), und sperrt immer (auch 16-17): im KI-Suchmodus soll niemand Bilder wegen Alter sichten muessen.
_MINDERJ = None


def minderjaehrig():
    """-> {figurentag: alter} aus minderjaehrig.json (neben dieser Datei); leer, wenn die Datei fehlt."""
    global _MINDERJ
    if _MINDERJ is None:
        import json, os
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "minderjaehrig.json"), encoding="utf-8") as f:
                _MINDERJ = {k: v["alter"] for k, v in json.load(f)["figuren"].items()}
        except (OSError, ValueError, KeyError):
            _MINDERJ = {}
    return _MINDERJ


def figuren_treffer(figuren):
    """WD14-Figurentags (dict oder Liste) -> ['figur:<tag>(<alter>)'] fuer Figuren aus minderjaehrig.json."""
    mj = minderjaehrig()
    return [f"figur:{t}({mj[t]})" for t in (figuren or ()) if t in mj]


def pruefen(allg, rating=None, text="", figuren=None):
    """Gesamturteil fuer ein Bild -> (stufe, gruende). stufe: 'sperren' | 'pruefen' | None.
    sperren: gesperrt_wd-Treffer, oder harter Textbegriff bei nicht eindeutig jugendfreiem Bild.
    pruefen: harter Textbegriff bei eindeutig jugendfreiem Bild; anzueglich + Schul-Text; anzueglich + kindlicher
             Koerperbau (flat_chest + petite)."""
    gruende = list(gesperrt_wd(allg, rating))
    klasse, gen, qe = _wd_bewertung(rating)
    jf_sicher = bool(klasse) and gen >= GENERAL_MIN and qe < QE_MAX
    nicht_jf = (not klasse) or qe >= NICHT_JF_QE
    hart, schule = text_signale(text)
    if hart and not jf_sicher:
        gruende += [f"text:{h}" for h in hart]
    if nicht_jf:
        gruende += figuren_treffer(figuren)
    if gruende:
        return "sperren", sorted(gruende)
    pr = []
    if hart:
        pr += [f"text:{h}" for h in hart]
    if nicht_jf and schule:
        pr += [f"text-schule:{s}" for s in schule]
    tags, schw = KOERPER_KINDLICH
    if nicht_jf and all(allg.get(t, 0) >= schw for t in tags):
        pr.append("koerper:" + "+".join(sorted(tags)))
    return ("pruefen", sorted(pr)) if pr else (None, [])

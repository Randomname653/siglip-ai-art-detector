#!/bin/sh
# p12_kette.sh — Lauf 2 (15.11.): p11 lernte "Telegram-Look = Mensch" (Band-Menschen ohne Telegram-KI dagegen).
# Jetzt Telegram-KI aus denselben Kanaelen als Gegengewicht: echte Review-Klicks (tg_klicks) plus eine Stichprobe
# der Auto-Quarantaene (tg_auto, Label vom Modell -> Gewicht je Bild x0.33). Telegram-Menschen (Band + Klicks) und
# Telegram-KI (Band-KI + Klicks + Auto) sind je EINE Gewichtungsgruppe mit halbem Quellenanteil.
cd "$(dirname "$0")/.." || exit 1
L=${DETEKTOR_DATEN:-daten}
PY=${PY:-python}
S=${STAMM:-p12z}
K=${TAG:-p12}
export PYTHONIOENCODING=utf-8
echo "$(date) start $S $K" > $L/${K}_status.log
schritt() {
    name=$1; shift
    echo "$(date) $name" >> $L/${K}_status.log
    "$@" > $L/${K}_$name.log 2>&1 || { echo "$(date) ABBRUCH in $name" >> $L/${K}_status.log; exit 1; }
}
Z="v3z2,v3z3,p2z,p3z,p4z,p5z"
G="midjourney_felix,nijijourney_p1atdev,midjourney_v6_scrape=midjourney;bandquellen,tg_klick_mensch=tg_mensch;bandquellen_ki,tg_klick_ki,tg_auto=tg_ki"
F="tg_auto=0.33,tg_mensch=0.5,tg_ki=0.5"
T="$PY train3.py --rating-ausgleich --kalib-p2 --rueckgrate siglip_mid --quelle-gruppe $G --quelle-faktor $F"
schritt btags    $PY bandquellen.py --tags
schritt bdubl    $PY bandquellen.py --dubletten
schritt bmani    $PY bandquellen.py --manifest
schritt tgmani   $PY tg_labels.py --manifest --auto 3000
schritt pack     $PY aufbau3.py --p8 --stamm $S
schritt tags     $PY tags_pack.py $S
schritt emb      $PY embed.py --rueckgrat siglip_mid --pack $S --aug
schritt embt     $PY embed.py --rueckgrat siglip_mid --pack $S --nur-split test
schritt train    $T --zusatz $Z,$S --tag $K
schritt train_b  $T --zusatz $Z,$S --tag ${K}b --seed-basis 100
for i in 0 1 2 3 4; do cp $L/kopf_${K}_s$i.npz $L/kopf_${K}x_s$i.npz; cp $L/kopf_${K}b_s$i.npz $L/kopf_${K}x_s$((i+5)).npz; done
schritt kalib    $PY kalibriere.py ${K}x
schritt band     $PY band_test.py p8sx p11x ${K}x --pack $S
schritt gleichfa $PY gleich_fa.py p8sx p11x ${K}x --json gleich_fa_${K}.json
schritt p2test   $PY p2_test.py p8sx p11x ${K}x
echo "$(date) ENDE ok" >> $L/${K}_status.log

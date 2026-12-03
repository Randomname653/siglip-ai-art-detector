#!/bin/sh
# p11_kette.sh — p8sx + Band-Bilder mit Danbooru-Beleg (bandquellen.py, 14./15.11.): Telegram-Menschen, die p8sx
# ins Band (0.5..0.9999) stellte, plus belegte KI. Sonst exakt die p8s-Konfiguration (SigLIP-Mitte, 2x5 Koepfe).
# Vergleich mit p8sx: Kanaele bei gleichem FA, Menschen-Testgruppen, Band-Test-Split (je Kuenstler getrennt).
# Aufruf mit STAMM=p11z TAG=p11 fuer den Probelauf; spaeter mit allen Daten z. B. STAMM=p12z TAG=p12.
cd "$(dirname "$0")/.." || exit 1
L=${DETEKTOR_DATEN:-daten}
PY=${PY:-python}
S=${STAMM:-p11z}
K=${TAG:-p11}
export PYTHONIOENCODING=utf-8
echo "$(date) start $S $K" > $L/${K}_status.log
schritt() {
    name=$1; shift
    echo "$(date) $name" >> $L/${K}_status.log
    "$@" > $L/${K}_$name.log 2>&1 || { echo "$(date) ABBRUCH in $name" >> $L/${K}_status.log; exit 1; }
}
Z="v3z2,v3z3,p2z,p3z,p4z,p5z"
G="midjourney_felix,nijijourney_p1atdev,midjourney_v6_scrape=midjourney;bandquellen_ki,aibooru=aibooru"
T="$PY train3.py --rating-ausgleich --kalib-p2 --rueckgrate siglip_mid --quelle-gruppe $G"
schritt manifest $PY bandquellen.py --manifest
schritt pack     $PY aufbau3.py --p7 --stamm $S
schritt tags     $PY tags_pack.py $S
schritt emb      $PY embed.py --rueckgrat siglip_mid --pack $S --aug
schritt embt     $PY embed.py --rueckgrat siglip_mid --pack $S --nur-split test
schritt train    $T --zusatz $Z,$S --tag $K
schritt train_b  $T --zusatz $Z,$S --tag ${K}b --seed-basis 100
for i in 0 1 2 3 4; do cp $L/kopf_${K}_s$i.npz $L/kopf_${K}x_s$i.npz; cp $L/kopf_${K}b_s$i.npz $L/kopf_${K}x_s$((i+5)).npz; done
schritt kalib    $PY kalibriere.py ${K}x
schritt band     $PY band_test.py p8sx ${K}x --pack $S
schritt gleichfa $PY gleich_fa.py p8sx ${K}x --json gleich_fa_${K}.json
schritt p2test   $PY p2_test.py p8sx ${K}x
echo "$(date) ENDE ok" >> $L/${K}_status.log

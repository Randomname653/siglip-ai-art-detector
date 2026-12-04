# The uncertainty band: research log (November – December 2026)

The released head (p8sx) separates human and AI art well on curated tests, but on a real Telegram anime
collection a stubborn group of images sits between "clearly human" and "auto-quarantine": p8sx probability
0.5 – 0.9999. Production sends this **band** (about 33,000 images) to manual review. This log records everything
that was tried to shrink it, what worked, what did not, and why. Scripts named here are in this repository; the
review tool and its click log belong to the surrounding image-sorting project and are not included.

## How we measure (and how not to)

- **Labels.** Human evidence comes from dated originals (Danbooru posts before 2022, matched by reverse image
  search), the uploader's own posts and an "era alibi" (the same picture posted somewhere before 08/2022). AI
  evidence comes from Danbooru/Pixiv AI flags (Pixiv `aiType 2`) and AI-only sources. Review clicks are labels for
  *testing only*; clicks faster than 0.5 s and a bulk import were discarded.
- **Ranked clicks are biased.** Once the review order follows a model's score, the clicked images are the ones that
  model ranks high; testing a new model on them flatters the old one. Only two click sets are unbiased:
  179 clicks made before the ranking changed (46 AI / 133 human) and a **random sample of the open band**
  (`zufall_liste.py`, 400 drawn, 223 labeled so far: 150 AI / 73 human). The random sample also shows the
  open band is about **two thirds AI**.
- **Channel shortcut.** Putting clicks into training raised the overall AUC but *lowered* it within channels that
  contain both classes (0.762 → 0.716): the model learned which channel an image came from. Clicks stay test-only;
  every comparison is also reported within mixed channels.
- **Paired bootstrap** on the same images for every comparison; with 46 AI clicks, differences below ~0.03 AUC were
  noise. This, not the models, was the bottleneck at the end, hence the random sample.

## What the band is not

- **Not Telegram's recompression.** 964 band images with their Danbooru original (`repost_test.py`): p8sx gives the
  same score to original and repost (median difference ±0.00); 90 % of band humans are above the 1 % threshold even
  as originals. The content itself is the problem: modern generators are prompted with quality/year tags to imitate
  exactly this kind of highly rated pre-2022 Danbooru art.
- **Not label noise.** Dated originals vs. band AI: AUC ≈ 0.5 for every head trained on the full data.
- **Not missing metadata.** Of 172,692 PNGs in the collection only ~1,000 carry generator metadata (A1111, NovelAI,
  ComfyUI, stealth), almost all already quarantined (`png_scan.py`, `meta_stichprobe.py`).
- **Not VAE traces.** Reconstruction error through SD1.5/SDXL autoencoders on native crops: 0.44–0.57
  (`vae_test.py`).

## What carries the signal

| step | script | result (AUC, band clicks) |
|---|---|---|
| p8sx alone | — | 0.72 (old clicks) |
| retrain p8sx with band evidence / Telegram clicks (p11x, p12x) | `bandquellen.py`, `tg_labels.py`, `aufbau3.py --p7/--p8` | no gain; learned "Telegram look = human" |
| linear probe on frozen features, *within* Danbooru | `schicht_probe.py` | SigLIP early layers 0.78 — but did not transfer |
| **native crops** instead of 512-px resize: up to 8 × 392 px by edge energy | `nativ_probe.py`, `nativ8.py` | DINOv2-L layer 16 0.79, SigLIP layer 12 0.75 |
| DINOv2-16 + DINOv3-L-20 late fusion | `dino3_probe.py`, `fusion_probe.py` | 0.81 (within channel 0.76) |
| band head v1 on all 33k band images (Danbooru evidence only: 4,244 human / 508 AI) | `band_merkmale.py`, `band_kopf.py` | 0.82 on all clicks of the time |
| + Pixiv AI evidence (→ ~1,000 AI images) | `band_pixiv_test.py`, `anreichern_band.py` | on the 179 unbiased clicks 0.71 → **0.82**, +0.11 [0.06, 0.16] |
| + evidence outside the band (reverse image search, Pixiv IDs from file names), p8sx weight 0.25 | `ki_belege_suche.py`, `band_extra.py`, `band_extra_test.py` | **v4: 0.862**, within channel 0.84 — production since 01.12. |
| LoRA fine-tuning of DINOv2-L (layers 0–15, r16 on q/v) on the same data | `lora_test.py` | 0.848 alone — same level as the frozen head |
| + 9,149 Wallhaven tag pairs (human pre-2022 image vs. text-to-image from its WD14 tags, 12 generators, both sides in Telegram format) | `lora_test.py --paare 10000` | alone 0.861; **LoRA + v4 + 0.25·p8sx: 0.935 vs 0.922** on 402 unbiased clicks, +0.013 [+0.002, +0.025] (`mess_zufall.py`) |

Lessons:

- **Downscaling destroyed the signal.** Everything that worked looks at native pixels (392-px crops, no resize).
- **Diverse AI evidence beat every architecture change.** The AI side was the bottleneck: ~500 Danbooru AI
  examples were not enough; adding ~1,000 Pixiv AI images gave the single biggest jump.
- **Then a plateau.** More of the same did nothing: NovelAI-v3 (15k), Pixiv daily rankings (AI and pre-2022 human,
  SFW and R-18, 2,500–5,000 each; `neue_ki_quellen.py`), 6,676 human images from source links (`link_ernte.py`),
  750 band images matched to local AI datasets (`ki_abgleich.py`) — all neutral (0.847–0.863 vs 0.862).
- **Fine-tuning reaches the same wall as the frozen head**; only content-matched pairs moved it, and only a little.

## img2img pilot: are repaints the blind spot?

Idea (B-Free style): content-matched pairs isolate the generator trace from content. Unlike the tag pairs above,
img2img keeps composition, colours and the artist's line work. `img2img_pilot.py`: 445 copies of the 201 human test
clicks through wai-illustrious, Illustrious, NoobAI (v-prediction) and Pony, strength 0.35–0.65, WD14 tags as
prompt, Telegram JPEG. Question: do the current models see the copy as more AI than its own original?

| model | copy > original | strength < 0.45 |
|---|---|---|
| v4 band head | 0.993 | 0.99 |
| LoRA (no pairs / tag pairs) | 0.998 / 0.996 | 0.99 |
| p8sx | 0.939 (NoobAI 0.82) | 0.93 |

Repeated at native resolution with no resampling at all (`I2I_NATIV=1`, 96 pairs, originals above 1.7 MP left out):
0.990 / 1.000 / 0.936 — the result was not a resampling shortcut. **The models already see img2img repaints**;
more such pairs add no information, so the planned 7,000-pair run was dropped. The hard AI in the band is something
else (heavier post-processing, upscalers, older generators or repost chains are open guesses).

## Cheap side signals (December 2026)

Tested against the ranking that went live on 03.12. (z(LoRA pairs) + z(v4) + 0.25·z(p8sx), AUC 0.935 on the 402 unbiased
clicks). "Humans freed" = share of humans below the threshold that still catches 95 % of the AI (random sample).

| signal | script | result |
|---|---|---|
| Telegram album: median p8sx of the other images in the same post (121 clicks have siblings) | `album_format_test.py` | alone 0.79, but adding it never helps (+0.25: ±0; +1.0: −0.045, CI excludes 0) — it repeats what p8sx already says |
| exact generator resolution (SDXL/Illustrious/Pony/NAI/SD1.5 buckets) | `album_format_test.py` | **16 % of AI vs 0.5 % of humans** (32 vs 1); the AI hits sit mid-band (rank percentile 46–100). As a rank bonus only +0.003 AUC, but a high-precision rule: 2,539 band images match |
| bucket after Telegram's downscale to 1280 (incl. Hires.fix 1.5×/2×) | same | 12 % vs 4 % — too many humans, dropped |
| local density in feature space (k nearest band neighbours, duplicates and same channel excluded) | `dichte_test.py` | AUC 0.43–0.47: if anything humans are denser; hurts in every variant |

**Several layers instead of one** (after Thapa, "Frozen CLIP and DINOv2 Features … The Effect of Layer and Pooling",
preprint 11/2026: single middle layers are fragile under JPEG, concatenating layers is the most robust). `mehrschicht.py`
extracts DINOv2-L and DINOv3-L layers 8/12/16/20/24 on the same native crops, per layer CLS, patch mean and patch std,
for the 11,565 v4 training images and the clicks. The rebuild of v4 from the new extraction matches exactly (0.914).
No combination beats the single layers, at C = 0.01, 0.003 or 0.001: all five layers 0.902–0.907 alone,
8/16/24 0.896–0.898, patch std alone 0.880, plus std never helps; in the live ranking every variant is −0.001 to −0.010.
On native crops and this domain, layer 16 (DINOv2) and 20 (DINOv3) already hold what the other layers add.
"Humans freed" moves between 70 % and 77 % across variants — one human in the random sample is 1.4 points, so this
spread is noise.

## Hard modern humans (December 2026)

The autopsy of 15 false alarms (images the ranking called AI that were human) found one style group: 11 × smooth
digital / 3D-looking human art. The band models had never seen *modern* human art of that kind — their human side is
pre-2022. Three ingredients were built for it (the scripts of this section and the previous one are not published
yet):

- **Held-out false-alarm test** (`fa_band_test.py`): 442 human images from the test/validation splits of three dated
  sources (Danbooru anime 2026, Danbooru non-anime, Wallhaven general pre-2022; artist-separated from training) that
  p8sx puts into the band, in Telegram simulation (long edge ≤ 1280, JPEG q87 4:2:0). Metric: share of these humans
  above the threshold that still catches 95 % (90 %) of the AI clicks; reported per source.
- **Hard humans** (`harte_menschen_lora.py`, `harte_paare_db.py`): the band LoRA (which never saw these images)
  scores 20k training-split images per source; everything above the 10 % quantile of the AI clicks is "hard". Danbooru
  images only from trusted artists (`kuenstler_check.py`: ≥ 20 posts before 2022, never an `ai-generated` /
  `ai-assisted` post, deleted ones included).
- **Inverted funnel** (`danbooru_vertrauen.py`, `vertrauen_mine.py`): 86 % of hard artists had no pre-2022 posts at all,
  so instead artists first: 4,104 trusted artists by post count, up to 6 posts each from 2023–2026 → 20,000 images,
  15 % of the artists held out. 4.4 % are hard → 724 hard modern anime humans. No pixel duplicates of any test click
  (`dubletten_klicks.py`). Optional text-to-image counterparts from each image's own WD14 tags
  (`harte_paare_gen.py`; anime models for anime motifs, SDXL base for the rest).

Results (LoRA + 0.25·p8sx; held-out humans / click humans above the 95 % threshold, lower is better):

| variant | training addition | held-out 95 % | held-out 90 % | click humans 95 % | AUC clicks |
|---|---|---|---|---|---|
| pairs (live since 03.12.) | — | 31.9 % | 23.8 % | 18.9 % | 0.931 |
| `hart` | 3,365 hard humans, 82 % Wallhaven | 28.3 % (Wallhaven 44 → 16, anime 24 → 34) | 11.8 % | 25.7 % | 0.926 |
| `hartp` | 1,301 hard humans + their AI counterparts | 33.5 % | 13.1 % | 35.4 % | 0.918 |
| `hartm` | 2,039 hard humans only (993 anime), ~10 % of human draws | **22.2 %**, even across all sources | **11.5 %** | 22.3 % | 0.931 |

- Hard humans work where there are enough of them; with too many Wallhaven images the model learned "Wallhaven look =
  human" and anime got worse.
- **AI counterparts generated from hard motifs hurt**: they look human, and the model started to doubt real AI in that
  style (median AI-click logit 3.74 → 2.94).
- **Gains on dated sources did not transfer to the Telegram clicks.** With six doubtful click labels removed (see below)
  every variant moves from 0.935 to 0.947; `hartm` vs. live: ΔAUC +0.0001 [−0.0045, +0.0047], click false alarms
  +3.5 points at 95 % recall, −2.4 points at 90 %. Not better in every metric, so production stays unchanged.
- **Label hygiene matters more than model tweaks at this point.** Six autopsy labels were doubtful; a reverse image
  search confirmed two human clicks (trusted artists, 0 AI posts) and could not resolve four, which are now excluded
  from the test (`label_korrektur.json`). Those six labels alone move the AUC by 0.012.

**Exact generator formats on proven humans** (`format_menschen_check.py`; rule: exact SDXL/NAI/SD1.5 bucket, long
edge ≠ 1280). Crops of human art can land on generator sizes by chance, so the click result (27 AI : 0 human) was
re-checked on large human sets:

| set | n | square buckets (1024², 768², 512²) | non-square buckets |
|---|---|---|---|
| Telegram images before 08/2022 (random sample) | 59,995 | 49 (0.08 %) | 3 (0.005 %) |
| Wallhaven pre-2022 originals | 9,928 | 0 | 0 |
| Danbooru 2023–2026 originals, trusted artists | 20,000 | 31 (0.15 %; 0.5 % of those ≤ 1280 px) | 0 |
| control: local AI datasets | 20,000 | 2,948 (14.7 %) | 4,350 (21.8 %) |

Square sizes are ordinary for human art; **non-square buckets are practically AI-only** (3 in 90k humans). Only the
non-square rule qualifies for a fast-confirm review stack (never auto-quarantine).

**Quarantine rescue** (`quarantaene_lora.py`): both band LoRAs score all 62,878 quarantined images (read-only). The 7
quarantined images with a proven human alibi rank 264–1,350 (one at 35,639); AUC 0.91 against the rest. The top of
the list holds almost no photos (13 in the top 1,200). Candidates are reviewed by the user before anything is restored
(`rettung_zurueck.py`: logged move back, the review tool re-evaluates restored files).

## Engineering notes from this round

- diffusers 0.40: `Img2ImgPipeline.from_pipe()` duplicated the whole model on the GPU (+6.6 GB); build it from
  `base.components` instead. With varying image sizes the CUDA cache grows per size until Windows spills into
  shared memory (50× slower) — `torch.cuda.empty_cache()` after every image.
- Never trust "the background job exited": one scoring run died at 18k/32k on a 13,408 × 9,247 image (out of RAM in
  the crop search). Wrap per-image work, checkpoint partial results.
- Child protection applies to every new image, including generated ones: originals and copies go through the WD14
  check in memory before anything is written (`img2img_pilot.py --wd-worker` bridges two Python environments).
  Downloads are checked at save time; hits are never stored or shown.

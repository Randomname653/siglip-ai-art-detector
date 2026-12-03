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

## Engineering notes from this round

- diffusers 0.40: `Img2ImgPipeline.from_pipe()` duplicated the whole model on the GPU (+6.6 GB); build it from
  `base.components` instead. With varying image sizes the CUDA cache grows per size until Windows spills into
  shared memory (50× slower) — `torch.cuda.empty_cache()` after every image.
- Never trust "the background job exited": one scoring run died at 18k/32k on a 13,408 × 9,247 image (out of RAM in
  the crop search). Wrap per-image work, checkpoint partial results.
- Child protection applies to every new image, including generated ones: originals and copies go through the WD14
  check in memory before anything is written (`img2img_pilot.py --wd-worker` bridges two Python environments).
  Downloads are checked at save time; hits are never stored or shown.

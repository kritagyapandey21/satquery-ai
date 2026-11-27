# SatQuery AI — Model training

This folder holds every trained component of SatQuery AI: how to reproduce it and what it scored.
All numbers below come from the runs whose logs and metric files are in this repo
(`models/*_metrics.json`, `training/*.log`). Seed 42 everywhere.

| Component | Data | Where it runs | Status |
|---|---|---|---|
| Land-cover classifier (ResNet-18) → VQA, captioning, grounding | EuroSAT RGB (Sentinel-2) | Local CPU | **Trained** |
| SAR water segmenter (U-Net) → `sar_segment`, verifier | Sen1Floods11 hand-labelled (Sentinel-1) | Local CPU | **Trained** |
| Qwen2-VL-2B LoRA → VQA, captioning | BigEarthNet.txt + BigEarthNet v2.0 | Colab T4 GPU | **Trained** (see §3) |

---

## 1. Land-cover classifier (remote-sensing adaptation)

ImageNet ResNet-18 fully fine-tuned on EuroSAT (27,000 Sentinel-2 RGB patches, 64×64 px at 10 m,
10 classes). The "untuned" baseline is the same ImageNet backbone frozen, with only a linear
head trained. That separates the gain from remote-sensing adaptation from the gain of simply having a
classifier head.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
# download https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip and unzip to datasets\eurosat
.\.venv\Scripts\python.exe training\train_landcover.py --data datasets\eurosat --epochs 5
```

Split: stratified 70/15/15 → 18,900 train / 4,050 val / 4,050 test. 5 epochs, AdamW + OneCycle
(lr 1e-3), batch 64, label smoothing 0.05, flips/rot90/brightness augmentation.
72 minutes on a Ryzen 5 7520U (CPU only).

**Test set (4,050 images, never used for training or model selection)**

| Model | Accuracy | Macro-F1 | ECE |
|---|---|---|---|
| ImageNet ResNet-18, frozen + linear head (untuned) | 91.53% | 0.911 | 0.020 |
| **ResNet-18 fine-tuned on EuroSAT (ours)** | **97.58%** | **0.975** | 0.043 |

Per-class F1, fine-tuned (untuned): AnnualCrop 0.965 (0.927) · Forest 0.991 (0.970) ·
HerbaceousVegetation 0.961 (0.903) · Highway 0.973 (0.809) · Industrial 0.980 (0.953) ·
Pasture 0.952 (0.898) · PermanentCrop 0.958 (0.853) · Residential 0.992 (0.967) ·
River 0.980 (0.853) · SeaLake 0.997 (0.982).

The largest gains are on the classes a generic model confuses most (Highway +16 F1 points,
River +13, PermanentCrop +11). Calibration error is slightly higher after fine-tuning (0.043 vs 0.020),
so the confidence the app shows is somewhat over-confident. Temperature scaling on the validation
split is a cheap follow-up.

**How the app uses it** (`backend/satquery/trained_models.py`, `TrainedRSBackend` in `backends.py`):
the raster is cut into 64 px tiles (up to a 32×32 grid) and every tile is classified.
- **VQA:** presence ("Is there water?"), area ("How much is forest?") or the dominant cover, answered
  from tile probabilities. The answer also carries a structured `water_present` flag for the verifier.
- **Captioning:** a sentence built from the land-cover composition.
- **Grounding:** the bounding box of the largest connected group of tiles of the requested class.

`samples/real_mosaic_s2.tif` (built by `samples/make_real_mosaic.py` from held-out test tiles) is a
4×4 scene with a known layout. The model labels 15 of its 16 tiles correctly.

---

## 2. SAR water segmenter

A small U-Net (1.9M parameters) trained on the hand-labelled Sen1Floods11 chips (Sentinel-1 VV/VH
in dB, 512×512, official splits). It replaces the app's Otsu threshold in `sar_segment`. VH is randomly
dropped during training, so the same model also works on VV-only rasters.

```powershell
.\.venv\Scripts\python.exe training\download_sen1floods11.py --out datasets\sen1floods11   # ~700 MB
.\.venv\Scripts\python.exe training\train_sar_water.py --data datasets\sen1floods11 --epochs 12
```

Training used 252 chips, with 89 for validation (best epoch chosen here), 90 for test and 15 for
Bolivia, a region never seen in training. Settings: 256 px random crops with rot/flip, masked BCE +
Dice loss, AdamW + OneCycle (lr 2e-3). 87 minutes on CPU.

**Water-class results (pixel level, no-data excluded)**

| Split | Otsu baseline IoU / F1 | **U-Net VV+VH** IoU / F1 | U-Net VV only IoU / F1 |
|---|---|---|---|
| Test (90 chips) | 0.211 / 0.349 | **0.627 / 0.771** | 0.490 / 0.658 |
| Bolivia, held-out region (15) | 0.350 / 0.519 | **0.689 / 0.816** | 0.691 / 0.817 |
| Validation (89) | 0.188 / 0.316 | 0.607 / 0.756 | 0.503 / 0.669 |

Otsu has high recall (0.73) but very low precision (0.23 on test): it labels most dark pixels as
water. The U-Net is roughly three times as precise (0.73) and keeps recall at 0.81. Without VH it
loses about 0.14 IoU on test but none on Bolivia.

The app's `sar_segment` now uses this model. Its trace reports the U-Net water fraction, the Otsu
fraction for comparison, the model's test IoU, and a confidence (mean per-pixel certainty) that the
cross-sensor verifier uses.

---

## 3. Qwen2-VL-2B LoRA on BigEarthNet.txt (GPU)

This is the report's main fine-tuning plan. It was run on a free Google Colab Tesla T4 on 27 Nov 2026
(about 4.5 hours end to end).

**What the run used**
- Subset per the report: 8,000 train and 500 val patches, plus all bench rows. Images are 448 px PNGs
  streamed from BigEarthNet v2.0.
- The Sentinel-1 download stopped partway (29 of about 55 GB), so 5,182 of 9,582 patches have a SAR
  image. All S2 images were extracted. Of the 112k planned training samples, 86,380 were available.
- 2.5-hour training budget: **12,368 samples** (seed 42), 773 steps, about 11.95 s/step, 154 minutes.
  LoRA r16 / α32 on the LLM q/k/v/o projections, lr 1e-4 with cosine decay, batch 4 × grad-accum 4,
  fp16. Only the answer tokens are supervised.
- Training loss went from 2.10 to about 0.43. Validation loss (400 samples) went
  0.593 → 0.527 → 0.512 → 0.512 at steps 250 / 500 / 750 / 773.
- Bounding-box rows were **not** trained (`--boxes-per-patch 0`, the report's stretch goal).

**Bench split: untuned vs LoRA** (identical seeded samples for both; 2,000 VQA, 200 caption,
300 box items; optical and SAR images mixed)

| Task | n | Untuned Qwen2-VL-2B | **+ BigEarthNet.txt LoRA** |
|---|---|---|---|
| VQA, all (binary + MCQ) | 2000 | 41.7% | **48.3%** |
| Binary yes/no | 1084 | 53.5% | **63.1%** |
| – count | 208 | 47.6% | **74.5%** |
| – area | 209 | 53.6% | **68.4%** |
| – adjacency | 455 | 54.3% | **59.1%** |
| – presence | 212 | 57.6% | 55.2% |
| – on optical / on SAR images | 722 / 362 | 53.5% / 53.6% | **63.8% / 61.6%** |
| Multiple choice (4 options) | 916 | 27.7% | **30.8%** |
| – presence / count | 122 / 93 | 27.9% / 25.8% | **39.3% / 41.9%** |
| – area / adjacency | 96 / 210 | 22.9% / 38.1% | 17.7% / 32.4% |
| – on optical / on SAR images | 629 / 287 | 28.8% / 25.4% | **32.0% / 28.2%** |
| Captioning BLEU-4 / CIDEr-D | 200 | 0.008 / 0.006 | **0.272 / 0.249** |
| Grounding Acc@IoU0.5 (not trained) | 300 | 0.3% | 1.0% (mean IoU 0.045 → 0.031) |

**How to read this**
- Fine-tuning gives a clear gain on yes/no questions (+9.6 points), with the biggest jumps on
  counting (+27) and area (+15). It works on both optical (+10.3) and SAR (+8.0) images, so a single
  model serves both sensors, as the cross-sensor verifier needs.
- Captioning goes from essentially unrelated text to the dataset's caption style
  (CIDEr-D 0.006 → 0.249).
- Multiple choice improves only slightly overall (+3.1). Area and adjacency MCQ get *worse*, so this
  short run clearly under-trains MCQ. The bench MCQ set also includes country, season and climate
  questions, which were deliberately left out of training (their small gains are spill-over).
- Grounding was not trained, and its numbers stay near zero, as expected.
- The run is small: about 11% of the planned 112k samples, because of the free-GPU time limit.
  A full epoch, or the 7B model, is the obvious next step. Accuracy is from a single seeded run
  with no confidence intervals.

**Artifacts:** the adapter (`adapter_model.safetensors`, 17.5 MB) and the prediction/metric JSON files
were lost. Colab reclaimed the T4 at its free-tier usage limit shortly after the run finished, before
the zip was downloaded. The numbers above were read from the notebook output (`eval_bench.py --compare`
and `training_info.json`), which is still visible in the Colab notebook. To get a usable adapter,
re-run the notebook after the GPU quota resets, with outputs saved to Google Drive (see
`training/qwen/run_all.sh`).

| Step | Script | Verified locally |
|---|---|---|
| Subset per report (8,000 train + 500 val patches, caption + ≤6 presence/area/count/adjacency/rel-pos Qs; all 15,029 bench rows) | `qwen/build_subset.py` | Yes. Gives 56,000 / 3,500 / 15,029 rows on the real parquet |
| Stream the S2/S1 archives (~118 GB, single tar.gz files) and keep only the 9,582 needed patches as 448 px PNGs | `qwen/extract_patches.py` | Yes, on the first patches of both archives |
| Chat JSONL, each question once with the optical image and once with the SAR image | `qwen/make_jsonl.py` | Yes |
| LoRA r16/α32 on the LLM attention layers, lr 1e-4, 1 epoch, answer-only loss | `qwen/train_lora.py` | Collator and label masking checked with the real Qwen2-VL processor |
| Untuned vs LoRA on bench: accuracy (binary/MCQ, per category and sensor), BLEU-4 + CIDEr-D, Acc@IoU0.5 | `qwen/eval_bench.py` | Metric functions unit-checked |
| All of the above in order | `qwen/SatQuery_Qwen2VL_LoRA_Kaggle.ipynb` | — |

To use the adapter in the app: unzip it to `models/qwen2vl-ben-lora/`, then set
`SATQUERY_VLM_BACKEND=qwen` and `QWEN_LORA_PATH=models/qwen2vl-ben-lora`. `QwenVLBackend` renders
GeoTIFFs with the same preprocessing as training (`backend/satquery/vlm_preprocess.py`), uses the same
system prompt and answer-format hints, reports the mean token probability as its confidence, and
converts the `[x0 y0, x1 y1]` box output into pixel coordinates.

## Limitations

- EuroSAT, BigEarthNet and most Sen1Floods11 chips are 10 m imagery, mostly from Europe. ISRO's
  Cartosat-2S / RISAT data are sub-metre over India, so accuracy there is unmeasured and likely lower.
- The land-cover model sees RGB only and expects bands in R, G, B order for app uploads.
- Change analysis and cloud checking are still the baseline heuristics and are flagged as such.

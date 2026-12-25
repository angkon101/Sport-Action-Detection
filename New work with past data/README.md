# CMAT-HOI on the thesis's existing (past) features

A complete, reproducible study that reuses the features already in the project. **No feature extraction is needed.** Every number in the paper is produced by the scripts in this folder.

> Results: [`RESULTS.md`](RESULTS.md) (generated when the programme finishes).

## The past data — what exists and what is missing

Every stored copy of the training data was audited:

| Location | Clips | Clips with pose: train / test | Notes |
|---|---|---|---|
| `../data/features/{Train,Test}` | 9,151 (+266 loose duplicates) | 5,629 / 6,408 (87.8%) · **162 / 2,743 (5.9%)** | the cache used by the thesis |
| `../archives/data_features.zip` | 9,417 | identical | backup of the above |
| `../archives/sports_features.zip` | 9,417 | identical | backup of the above |
| `../archives/features.zip` | 2,283 recoverable (file truncated) | test: 118 / 2,029 | partial copy, same problem |

Visual (ResNet-50) features are complete everywhere. Pose, object and HOI features are missing for most original *test* clips, because the original extraction ran the detectors under FP16 autocast, which returns no detections on the GTX 1650.

**How this study handles it.** Instead of hiding the gap, the method is built around it:
1. **Leakage-free protocol.** UCF101 official split-1 groups: test = groups 1–7, validation = 8–10, train = 11–25; UCF Sports grouped by source video. Clips with and without detections then occur in train, validation *and* test.
2. **Presence-aware missing tokens.** When a clip has no detection for a stream in any frame, that stream is replaced by a learned "missing" token instead of normalised zeros.
3. **Modality dropout** (variant `cmat_hoi_md`) trains the model to cope with absent streams.
4. **Validation-only tuning** of learning rate, weight decay and dropout for every model family; the test split is evaluated once per run.

## Two recipes, both reported

| Run name | What it is |
|---|---|
| `results/thesis_recipe/` | The thesis's hyper-parameters, no presence flags: the faithful reference (51 + 6 runs, carried over from `../New Update`). |
| `results/robust/` | Presence-aware missing tokens + validation-tuned hyper-parameters: the proposed recipe. |

Each recipe covers: the main comparison (visual / 4-stream average-pool, HOI-BiLSTM, CMAT-HOI, CMAT-HOI + modality dropout), 7 stream ablations, 6 component ablations (group protocol) and the leakage experiment (original 70/30 split), each with 3 seeds.

## Reproduce

```powershell
pip install -r requirements.txt
python scripts/pack_features.py --version v1            # packs ../data/features into data/features_v1_packed.pt
powershell -File scripts/run_all.ps1                     # whole programme, resumable (~5 h on a GTX 1650)
python -m pytest tests -q
```

Individual steps:

```bash
python scripts/run_experiments.py --set main --protocol group          # tuning runs automatically first
python scripts/run_experiments.py --set streams --protocol group
python scripts/run_experiments.py --set components --protocol group
python scripts/run_experiments.py --set leakage --protocol random
python scripts/analyze.py --run-name robust --protocol group           # tables + figures -> paper/
python scripts/make_results_md.py
python scripts/export_model.py                                         # -> checkpoints/cmat_hoi_final.pt
```

## Apps

The apps take a raw video, so they run the FP32 extractor (`cmat_hoi/features/extractor.py`) on that clip; the classifier is the model trained here.

```bash
streamlit run apps/app_streamlit.py
python apps/app_gradio.py --share
python apps/app_desktop.py
python apps/demo_realtime.py --camera 0
```

> The deployed model was trained on features from the *original* extractor (FP16 on the thesis machine), while the apps extract features in FP32. The visual stream is identical; pose/object detections are more complete in the apps than in most training clips. The presence-aware design is meant to absorb that difference, but expect some shift.

## Layout

`cmat_hoi/` library (features, data, models, training, evaluation, viz, inference) · `configs/experiments.yaml` every experiment · `scripts/` runners and analysis · `apps/` four front-ends · `paper/` IEEE LaTeX · `results/` per-run logs, predictions and analysis · `tests/` regression tests.

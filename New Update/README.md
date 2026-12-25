# CMAT-HOI v2 — Cross-Modal Attention Transformer for Human–Object Interaction Sports Action Recognition

A complete, reproducible rebuild of the thesis project: feature extraction, models, a leakage-free evaluation protocol, all experiments (3 seeds each), analysis, apps and the paper. **Every number in the paper is produced by the scripts in this folder.**

> Results table: see [`RESULTS.md`](RESULTS.md) (generated after the experiments finish).

## Why a rebuild — audit of the original project

| Problem in the original | Evidence | Fix in v2 |
|---|---|---|
| **94% of test clips had empty pose / object / HOI features.** | 162 of 2,743 test clips had non-zero pose. On the GTX 1650 with current PyTorch, FP16 autocast makes Keypoint/Faster R-CNN return *zero* detections. | All extractors run in FP32 (`cmat_hoi/features/extractor.py`); a test guards against regressions. Raw detections are cached. |
| **Train/test leakage.** | The clip-level 70/30 split puts 98.0% of test clips in a group (same actor/scene) also used for training. A plain ResNet-50 + average-pool baseline scores ~97% on it. | Group-disjoint protocol (UCF101 official split-1: groups 1–7 test, 8–10 val, 11–25 train; UCF Sports grouped by source video). |
| **Test-set model selection.** | The 90.19% headline was the best of 45 epochs *on the test set* (final epoch: 69.23%). | A separate validation split selects checkpoints. Test is evaluated once. |
| **Ablation numbers were never measured.** | `pipelines/run_local.py` hard-codes M1–M6 = 48.2 / 28.6 / 14.5 / 62.4 / 71.8 / 81.3. | 7 stream ablations + 6 component ablations, each trained with 3 seeds. |
| Smaller defects | HOI computed from an all-zero skeleton when no person was found; velocities against missing frames; constant keypoint "visibility"; two apps imported a non-existent class. | Fixed in `derive.py` and a single shared `inference.py`. |

## Layout

```
cmat_hoi/                 library
  features/extractor.py   frame sampling + FP32 ResNet-50 / Keypoint R-CNN / Faster R-CNN
  features/derive.py      raw detections -> pose[16,85], object[16,7], hoi[16,16]
  data/splits.py          group (leakage-free) and random (original) protocols
  data/dataset.py         packed in-memory store, train-only z-normalisation
  models/cmat_hoi.py      CMAT-HOI (every component switchable for ablation)
  models/baselines.py     visual/4-stream average-pool MLP, HOI-BiLSTM
  training/               focal loss + smoothing, feature augmentation, engine
  evaluation/             metrics (+bootstrap CI), modality masking, gates, saliency
  viz/plots.py            paper figures
  inference.py            video -> prediction + annotated frames (used by all apps)
configs/experiments.yaml  every experiment in the paper
scripts/                  make_splits, extract_features, pack_features, run_experiments,
                          analyze, export_model, draw_architecture, build_notebook
apps/                     Streamlit, Gradio, Tkinter desktop, real-time webcam
notebooks/                end-to-end Colab/Kaggle/local notebook
paper/                    IEEE-format LaTeX (main.tex, sections/, tables/, figures/)
results/                  per-run results (history, predictions, metrics), analysis
tests/                    regression tests (leakage, missing-data handling, FP32 detection)
```

## Reproduce (Windows PowerShell or bash; run inside `New Update/`)

```bash
pip install -r requirements.txt
python scripts/make_splits.py --video-root "../Model Data" \
    --orig-train data/splits/original/train_split_70.json --orig-test data/splits/original/test_split_30.json
python scripts/extract_features.py --video-root "../Model Data"     # ~11 h on a GTX 1650, resumable
python scripts/pack_features.py --version v2
python scripts/run_experiments.py --set main        --protocol group
python scripts/run_experiments.py --set streams     --protocol group
python scripts/run_experiments.py --set components  --protocol group
python scripts/run_experiments.py --set leakage     --protocol random
python scripts/analyze.py --features v2 --protocol group             # tables + figures -> paper/
python scripts/analyze.py --features v2 --protocol random
python scripts/export_model.py                                       # -> checkpoints/cmat_hoi_final.pt
python -m pytest tests -q
```

`scripts/queue_v2.ps1` runs everything after extraction unattended. The original thesis features can be re-evaluated with `--features v1` after `python scripts/pack_features.py --version v1`.

## Apps

```bash
streamlit run apps/app_streamlit.py        # browser dashboard
python apps/app_gradio.py --share          # Colab/Kaggle web app with webcam recording
python apps/app_desktop.py                 # native Tkinter app
python apps/demo_realtime.py --camera 0    # live webcam (labels refresh every few s on a GTX 1650)
```

## Paper

`paper/main.tex` (IEEEtran). Upload the `paper/` folder to Overleaf, or compile locally with `latexmk -pdf main.tex`. Tables in `paper/tables/` and figures in `paper/figures/` are regenerated by `scripts/analyze.py`.

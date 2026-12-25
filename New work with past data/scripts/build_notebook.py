"""Generate notebooks/CMAT_HOI_full_pipeline.ipynb (Colab / Kaggle / local)."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

cells = [
    ("md", "# CMAT-HOI — full reproducible pipeline\n"
           "Runs every step of the paper end-to-end: splits → FP32 feature extraction → all experiments "
           "(3 seeds) → analysis, tables and figures → model export.\n\n"
           "**Expected layout:** this folder (`New Update/`) next to `Model Data/{Train,Test}/<Class>/*.avi`. "
           "On Colab/Kaggle, upload both or mount them, and set `VIDEO_ROOT` below.\n\n"
           "Runtime on a GTX 1650 (4 GB): extraction ≈ 11 h for 9,151 clips; each 45-epoch training run 2–10 min."),
    ("code", "import os, sys, subprocess\n"
             "PROJECT = os.path.abspath('.') if os.path.exists('cmat_hoi') else os.path.abspath('..')\n"
             "os.chdir(PROJECT); sys.path.insert(0, PROJECT)\n"
             "VIDEO_ROOT = os.environ.get('VIDEO_ROOT', '../Model Data')\n"
             "def run(cmd):\n"
             "    print('$', cmd); r = subprocess.run(cmd, shell=True); assert r.returncode == 0, cmd\n"
             "run('pip install -q -r requirements.txt')\n"
             "import torch; print(torch.__version__, torch.cuda.is_available() and torch.cuda.get_device_name(0))"),
    ("md", "## 1. Leakage-free splits\nGroup protocol (UCF101 official split-1 groups 1–7 = test, 8–10 = validation) "
           "and the original clip-level 70/30 split for the leakage analysis."),
    ("code", "run(f'python scripts/make_splits.py --video-root \"{VIDEO_ROOT}\" '\n"
             "    '--orig-train data/splits/original/train_split_70.json --orig-test data/splits/original/test_split_30.json')"),
    ("md", "## 2. Feature extraction (FP32, resumable)\nRe-run this cell after an interruption; finished clips are skipped."),
    ("code", "run(f'python scripts/extract_features.py --video-root \"{VIDEO_ROOT}\" --out data/features_v2')\n"
             "run('python scripts/pack_features.py --version v2')"),
    ("md", "## 3. Experiments\nMain comparison, stream ablation, component ablation (group protocol) and the "
           "leakage experiment (random protocol). Completed runs are skipped."),
    ("code", "for s in ['main', 'streams', 'components']:\n"
             "    run(f'python scripts/run_experiments.py --set {s} --protocol group')\n"
             "run('python scripts/run_experiments.py --set leakage --protocol random')"),
    ("md", "## 4. Analysis, tables, figures, export"),
    ("code", "run('python scripts/analyze.py --features v2 --protocol group')\n"
             "run('python scripts/analyze.py --features v2 --protocol random')\n"
             "run('python scripts/export_model.py')"),
    ("code", "import pandas as pd\n"
             "df = pd.read_csv('results/v2/group/analysis/summary.csv')\n"
             "df[['name','seeds','top1_mean','top1_std','top5_mean','macro_f1_mean','top1_ucf101_subset_mean']].sort_values('top1_mean', ascending=False)"),
    ("md", "## 5. Try the model on a video"),
    ("code", "from cmat_hoi.inference import ActionRecognizer\n"
             "import glob\n"
             "rec = ActionRecognizer('checkpoints/cmat_hoi_final.pt')\n"
             "clip = sorted(glob.glob(f'{VIDEO_ROOT}/Test/*/*.avi'))[0]\n"
             "r = rec.predict_video(clip); print(clip); r['top']"),
]

nb = {"cells": [], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                 "accelerator": "GPU"}, "nbformat": 4, "nbformat_minor": 5}
for kind, src in cells:
    c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src}
    if kind == "code":
        c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)
out = ROOT / "notebooks" / "CMAT_HOI_full_pipeline.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)

# 1) full v1 programme  2) resume v2 extraction  3) full v2 programme. Every step is resumable.
Set-Location "E:\Akhi Thesis\New Update"
while (Get-Process -Id 12264 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 30 }
"[queue] v1 programme start $(Get-Date)"
python -u scripts/run_experiments.py --set main --protocol group --features v1
python -u scripts/run_experiments.py --set streams --protocol group --features v1
python -u scripts/run_experiments.py --set components --protocol group --features v1
python -u scripts/analyze.py --features v1 --protocol group
python -u scripts/analyze.py --features v1 --protocol random
"[queue] v1 DONE $(Get-Date)"
python -u scripts/extract_features.py --video-root "../Model Data" --out data/features_v2 *> data/logs/extract2.log
python -u scripts/pack_features.py --version v2
python -u scripts/run_experiments.py --set main --protocol group
python -u scripts/run_experiments.py --set streams --protocol group
python -u scripts/run_experiments.py --set components --protocol group
python -u scripts/run_experiments.py --set leakage --protocol random
python -u scripts/analyze.py --features v2 --protocol group
python -u scripts/analyze.py --features v2 --protocol random
python -u scripts/export_model.py
"[queue] ALL DONE $(Get-Date)"

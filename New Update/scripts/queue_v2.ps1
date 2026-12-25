# Waits for feature extraction to finish, then runs the full experimental programme.
Set-Location "E:\Akhi Thesis\New Update"
$extractPid = Get-Content data\logs\extract.pid
while (Get-Process -Id $extractPid -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 120 }
while (Get-Process -Id (Get-Content data\logs\v1.pid) -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 }
"[queue] extraction finished $(Get-Date)"
python -u scripts/extract_features.py --video-root "../Model Data" --out data/features_v2   # retry any failures
python -u scripts/pack_features.py --version v2
python -u scripts/run_experiments.py --set main --protocol group
python -u scripts/run_experiments.py --set streams --protocol group
python -u scripts/run_experiments.py --set components --protocol group
python -u scripts/run_experiments.py --set leakage --protocol random
python -u scripts/analyze.py --features v2 --protocol group
python -u scripts/analyze.py --features v2 --protocol random
python -u scripts/export_model.py
"[queue] ALL DONE $(Get-Date)"

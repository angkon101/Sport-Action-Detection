# Runs after the master queue finishes: completes the v1 component ablation (pooling_avg crashed on a GPU clash).
Set-Location "E:\Akhi Thesis\New Update"
while (Get-Process -Id 25736 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 60 }
python -u scripts/run_experiments.py --exp pooling_avg --protocol group --features v1
python -u scripts/analyze.py --features v1 --protocol group
python -u scripts/make_results_md.py
"[post_queue] DONE $(Get-Date)"

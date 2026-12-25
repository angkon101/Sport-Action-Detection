Set-Location "E:\Akhi Thesis\New Update"
while (Get-Process -Id 30256 -ErrorAction SilentlyContinue) { Start-Sleep -Seconds 15 }
python -u scripts/run_experiments.py --exp pooling_avg --protocol group --features v1
python -u scripts/analyze.py --features v1 --protocol group
python -u scripts/make_results_md.py
"[fix_v1] DONE $(Get-Date)"

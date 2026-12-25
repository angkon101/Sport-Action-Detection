# Complete study on the thesis's cached (past) features. Every step is resumable; re-run this file after an interruption.
Set-Location "E:\Akhi Thesis\New work with past data"
"[queue] start $(Get-Date)"
# 1) reference: thesis recipe (original hyper-parameters, no presence flags) - complete the component ablation
python -u scripts/run_experiments.py --exp pooling_avg --protocol group --run-name thesis_recipe --tune off --presence off
# 2) robust recipe: validation-only tuning (runs automatically first) + all experiments
python -u scripts/run_experiments.py --set main --protocol group
python -u scripts/run_experiments.py --set streams --protocol group
python -u scripts/run_experiments.py --set components --protocol group
python -u scripts/run_experiments.py --set leakage --protocol random
# 3) analysis, tables, figures, results summary, deployable model
python -u scripts/analyze.py --run-name robust --protocol group
python -u scripts/analyze.py --run-name robust --protocol random
python -u scripts/analyze.py --run-name thesis_recipe --protocol group
python -u scripts/analyze.py --run-name thesis_recipe --protocol random
python -u scripts/make_results_md.py
python -u scripts/export_model.py
"[queue] ALL DONE $(Get-Date)"

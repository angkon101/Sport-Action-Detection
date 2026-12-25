"""Hold idle-sleep off until the given PID exits:  python scripts/keep_awake_while.py <pid>"""
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cmat_hoi.system import keep_awake

pid = sys.argv[1]
keep_awake()
while str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout:
    time.sleep(60)

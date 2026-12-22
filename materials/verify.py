"""Run public, offline, standard-library checks without training or downloading models."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
checks = ["D01/verify.py", "D02/verify.py", "D04/verify.py", "D05/verify_splits.py",
          "D08/check_loss.py", "D09/tabulate.py", "D12/verify.py", "D13/verify.py",
          "D14/verify.py"]
for name in checks:
    script = root / name
    print(name, flush=True)
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script)], cwd=script.parent, check=True)
print(f"Passed {len(checks)} checks.")

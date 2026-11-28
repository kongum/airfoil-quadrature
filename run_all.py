"""Run every script in tests/ and analysis/ and save each one's output to output/<folder>/<name>.txt.

Run from the project root:  python run_all.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
shutil.rmtree(ROOT / "output", ignore_errors=True)

for folder in ("tests", "analysis"):
    out_dir = ROOT / "output" / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    for script in sorted((ROOT / folder).glob("*.py")):
        if script.name == "__init__.py":
            continue
        module = f"{folder}.{script.stem}"
        print(f"running {module} ...")
        result = subprocess.run([sys.executable, "-m", module], cwd=ROOT,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out_dir / f"{script.stem}.txt").write_text(result.stdout, encoding="utf-8")
        if result.returncode != 0:
            print(f"  failed (exit code {result.returncode}), see output/{folder}/{script.stem}.txt")

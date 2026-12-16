"""Shim: the MSM eval scenarios now live in eval/msm/run_eval.py."""
import runpy
import sys
from pathlib import Path

_target = Path(__file__).resolve().parent / "msm" / "run_eval.py"
try:
    runpy.run_path(str(_target), run_name="__main__")
except SystemExit as exc:
    sys.exit(exc.code)

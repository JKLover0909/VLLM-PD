"""S2b: root eval shim delegates to the MSM eval under eval/msm/."""
from pathlib import Path


def test_eval_shim_preserves_constitution_command():
    shim = (Path(__file__).resolve().parents[2] / "eval" / "run_eval.py").read_text(encoding="utf-8")
    assert "msm" in shim and "run_eval" in shim  # delegates into eval/msm
    target = Path(__file__).resolve().parents[2] / "eval" / "msm" / "run_eval.py"
    assert target.is_file()
    src = target.read_text(encoding="utf-8")
    assert 'parents[2]' in src  # ROOT resolves to agent/ after bump

"""Canonical paths for theory-validation and simulation outputs."""

from pathlib import Path


SIMULATION_DIR = Path(__file__).resolve().parent.parent
RESULT_GROUPS = {
    "theory_validation": Path("01-理论推导与数值验证") / "结果",
    "uniform_disorder": (
        Path("02-实际数值仿真") / "01-均匀随机相变" / "结果"
    ),
    "disordered_spectrum": (
        Path("02-实际数值仿真") / "02-无序能谱与态" / "结果"
    ),
    "dtl": Path("02-实际数值仿真") / "03-DTL实验仿真" / "结果",
}
RESULT_DIRECTORIES = {
    group: SIMULATION_DIR / relative_path
    for group, relative_path in RESULT_GROUPS.items()
}


def result_path(group, filename):
    """Return a path in a named result group and create its directory."""
    try:
        target_dir = RESULT_DIRECTORIES[group]
    except KeyError as error:
        valid = ", ".join(sorted(RESULT_GROUPS))
        raise ValueError(
            f"unknown result group {group!r}; expected one of: {valid}"
        ) from error
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename

"""Reloading generalization runs: no training when switched off, no registry rewrites."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from utils.cache import TrainingNotAllowedError
from utils.generalization import run_generalization
from utils.results import write_run_manifest

if TYPE_CHECKING:
    from pathlib import Path

N_WINDOWS = 20
LOCATIONS = ("A-1", "B-2")


def _features() -> dict[str, pd.DataFrame]:
    """Volunteers 01 and 03 in both trials, 02 in Trial 01 only; one feature per location."""
    rows = [
        {
            "scenario": "1",
            "user": user,
            "trial": trial,
            "location": location,
            "group_id": f"{user}_{trial}_{location}",
            "window_idx": window,
            "feature": float(LOCATIONS.index(location)) + 0.01 * window,
        }
        for user in ("01", "02", "03")
        for trial in ("01", "02")
        if user != "02" or trial == "01"
        for location in LOCATIONS
        for window in range(N_WINDOWS)
    ]
    return {"Fusion": pd.DataFrame(rows)}


def _run(results_dir: Path, **flags: bool) -> pd.DataFrame:
    return run_generalization(
        _features(),
        models=("RF",),
        bands=("Fusion",),
        params_lookup={("RF", "Fusion"): {"n_estimators": 3}},
        train_splits=("block",),
        test_size=0.3,
        random_state=42,
        n_blocks=10,
        n_jobs=1,
        results_dir=results_dir,
        preproc_opts={"normalization": "none"},
        feat_opts={"window_size": 60},
        **flags,
    )


def _registry_bytes(results_dir: Path) -> dict[str, bytes]:
    files = [results_dir / "runs.csv", results_dir / "runs_folds.csv"]
    files += sorted((results_dir / "manifests").glob("*.json"))
    return {path.name: path.read_bytes() for path in files}


def test_training_switched_off_raises_on_a_cache_miss(tmp_path: Path) -> None:
    with pytest.raises(TrainingNotAllowedError, match="No cached predictions"):
        _run(tmp_path, allow_training=False)
    assert not list(tmp_path.glob("predictions/*.parquet"))


def test_force_retrain_needs_training_switched_on(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="allow_training"):
        _run(tmp_path, force_retrain=True, allow_training=False)


def test_reload_keeps_predictions_and_leaves_the_registry_untouched(tmp_path: Path) -> None:
    trained = _run(tmp_path)
    before = _registry_bytes(tmp_path)

    reloaded = _run(tmp_path, allow_training=False)

    pd.testing.assert_frame_equal(reloaded, trained, check_dtype=False)  # parquet: room int
    assert _registry_bytes(tmp_path) == before


def test_reload_records_a_run_missing_from_the_registry(tmp_path: Path) -> None:
    _run(tmp_path)
    (tmp_path / "runs.csv").unlink()

    _run(tmp_path, allow_training=False)

    assert (tmp_path / "runs.csv").exists()


def test_identical_manifest_is_not_rewritten(tmp_path: Path) -> None:
    run_id = "ml__rf__fusion__generalization__none__s42__abcdef"
    path = write_run_manifest(run_id, {"seed": 42}, results_root=tmp_path)
    first = path.read_bytes()

    write_run_manifest(run_id, {"seed": 42}, results_root=tmp_path)

    assert path.read_bytes() == first
    with pytest.raises(RuntimeError, match="collision"):
        write_run_manifest(run_id, {"seed": 43}, results_root=tmp_path)


def test_feature_table_is_separable() -> None:
    """Guard for the tests above: the synthetic feature separates the two locations."""
    df = _features()["Fusion"]
    means = df.groupby("location")["feature"].mean()
    assert np.diff(means.to_numpy())[0] > 0

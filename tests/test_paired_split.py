from __future__ import annotations

import pandas as pd
import pytest

from utils.cache import make_run_id, parse_run_id
from utils.ML.ml_pipeline import (
    paired_localization_metrics,
    paired_split_masks,
    paired_test_set,
    split_dataframe,
    split_paired,
)

N_WINDOWS = 20
SPLIT = {"test_size": 0.3, "random_state": 42, "n_blocks": 10}


def _windows() -> pd.DataFrame:
    rows = [
        {
            "user": user,
            "trial": trial,
            "location": location,
            "group_id": f"{user}_{trial}_{location}",
            "window_idx": window,
        }
        for user in ("01", "03")
        for trial in ("01", "02")
        for location in ("A-1", "B-2")
        for window in range(N_WINDOWS)
    ]
    return pd.DataFrame(rows)


def _ids(frame: pd.DataFrame) -> set[tuple[str, int]]:
    return set(zip(frame["group_id"], frame["window_idx"], strict=True))


def test_split_paired_trains_on_trial_01_blocks_only() -> None:
    df = _windows()
    train_df, test_df = split_paired(df, **SPLIT)

    assert set(train_df["trial"]) == {"01"}
    assert _ids(train_df).isdisjoint(_ids(test_df))
    test_sets = paired_test_set(test_df)
    assert set(test_sets) == {"within", "cross"}
    # The whole of trial 02 is the cross-session test set.
    assert _ids(test_df.loc[test_sets == "cross"]) == _ids(df.loc[df["trial"] == "02"])


def test_split_paired_matches_the_block_split_of_trial_01() -> None:
    df = _windows()
    train_df, test_df = split_dataframe(df, split_mode="paired", **SPLIT)
    block_train, block_test = split_dataframe(
        df.loc[df["trial"] == "01"], split_mode="block", **SPLIT
    )

    assert _ids(train_df) == _ids(block_train)
    assert _ids(test_df.loc[paired_test_set(test_df) == "within"]) == _ids(block_test)


def test_split_paired_requires_both_trials() -> None:
    df = _windows()
    with pytest.raises(ValueError, match="trial-02"):
        split_paired(df.loc[df["trial"] == "01"], **SPLIT)


def test_paired_metrics_report_cross_unprefixed_and_within_prefixed() -> None:
    predictions = pd.DataFrame(
        {
            "trial": ["01", "01", "02", "02"],
            "true_position": ["A-1", "B-2", "A-1", "B-2"],
            "pred_position": ["A-1", "B-2", "A-1", "A-1"],
            "true_room": ["R1"] * 4,
            "pred_room": ["R1"] * 4,
            "distance_error": [0.0, 0.0, 0.0, 2.0],
        }
    )
    metrics = paired_localization_metrics(predictions)

    assert metrics["position_accuracy"] == pytest.approx(0.5)
    assert metrics["within_position_accuracy"] == pytest.approx(1.0)
    assert metrics["mean_distance_error"] == pytest.approx(1.0)
    assert metrics["within_mean_distance_error"] == pytest.approx(0.0)


def test_run_id_accepts_paired_split() -> None:
    run_id = make_run_id(
        family="ml",
        model="RF",
        band="Fusion",
        split="paired",
        normalization="empty_baseline",
        baseline_scope="per_session",
        seed=42,
        config={},
    )
    assert parse_run_id(run_id)["split"] == "paired"


def test_paired_split_masks_match_split_paired() -> None:
    df = _windows()
    train_df, test_df = split_paired(df, **SPLIT)
    train_mask, test_masks = paired_split_masks(df, **SPLIT)

    assert _ids(df.loc[train_mask]) == _ids(train_df)
    assert _ids(df.loc[test_masks["within"]]) == _ids(test_df.loc[test_df["trial"] == "01"])
    assert _ids(df.loc[test_masks["cross"]]) == _ids(test_df.loc[test_df["trial"] == "02"])
    assert not (train_mask & test_masks["within"]).any()

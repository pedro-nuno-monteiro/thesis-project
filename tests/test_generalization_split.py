from __future__ import annotations

import pandas as pd
import pytest

from utils.cache import make_run_id, parse_run_id
from utils.generalization import (
    RESOLUTION_LEVELS,
    chance_resolution,
    condition_metrics,
    condition_summary,
    generalization_folds,
    resolution_accuracy,
    resolution_summary,
    split_generalization,
    usable_resolution,
)
from utils.ML.ml_pipeline import split_dataframe
from utils.results import location_distance_error, room_label_for_location

N_WINDOWS = 20
SPLIT = {"test_size": 0.3, "random_state": 42, "n_blocks": 10}
SESSION_USERS = ("01", "03")


def _windows() -> pd.DataFrame:
    """Volunteers 01 and 03 recorded in both trials, 02 only in Trial 01."""
    rows = [
        {
            "user": user,
            "trial": trial,
            "location": location,
            "group_id": f"{user}_{trial}_{location}",
            "window_idx": window,
        }
        for user in ("01", "02", "03")
        for trial in ("01", "02")
        if user in SESSION_USERS or trial == "01"
        for location in ("A-1", "B-2")
        for window in range(N_WINDOWS)
    ]
    return pd.DataFrame(rows)


def _ids(frame: pd.DataFrame) -> set[tuple[str, int]]:
    return set(zip(frame["group_id"], frame["window_idx"], strict=True))


def test_one_fold_per_volunteer_with_trial_01() -> None:
    assert generalization_folds(_windows()) == ["01", "02", "03"]


@pytest.mark.parametrize("train_split", ["block", "random"])
def test_session_volunteer_fold_has_all_four_conditions(train_split: str) -> None:
    df = _windows()
    train_df, test_df = split_generalization(
        df, held_out_user="03", train_split=train_split, **SPLIT
    )

    assert set(train_df["user"]) == {"01", "02"}
    assert set(train_df["trial"]) == {"01"}
    assert _ids(train_df).isdisjoint(_ids(test_df))
    by_condition = dict(list(test_df.groupby("condition")))
    assert set(by_condition) == {"matched", "new_session", "new_person", "new_person_session"}
    assert set(by_condition["matched"]["user"]) == {"01", "02"}
    # New session = the training volunteers' Trial 02 (only 01 has one here).
    assert _ids(by_condition["new_session"]) == _ids(df.query("user == '01' and trial == '02'"))
    assert _ids(by_condition["new_person"]) == _ids(df.query("user == '03' and trial == '01'"))
    assert _ids(by_condition["new_person_session"]) == _ids(
        df.query("user == '03' and trial == '02'")
    )


def test_non_session_volunteer_fold_has_no_new_person_session() -> None:
    _, test_df = split_generalization(_windows(), held_out_user="02", **SPLIT)

    assert set(test_df["condition"]) == {"matched", "new_session", "new_person"}
    assert set(test_df.loc[test_df["condition"] == "new_session", "user"]) == {"01", "03"}


def test_block_training_matches_the_block_split_of_the_training_volunteers() -> None:
    df = _windows()
    train_df, test_df = split_generalization(df, held_out_user="03", **SPLIT)
    pool = df.query("user != '03' and trial == '01'")
    block_train, block_test = split_dataframe(pool, split_mode="block", **SPLIT)

    assert _ids(train_df) == _ids(block_train)
    assert _ids(test_df.loc[test_df["condition"] == "matched"]) == _ids(block_test)


def test_unknown_volunteer_or_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="no windows"):
        split_generalization(_windows(), held_out_user="09", **SPLIT)
    with pytest.raises(ValueError, match="Unknown train_split"):
        split_generalization(_windows(), held_out_user="01", train_split="group", **SPLIT)


def test_condition_metrics_add_matched_session_volunteers() -> None:
    predictions = pd.DataFrame(
        {
            "model": "RF",
            "dataset": "Fusion",
            "train_split": "block",
            "fold": "03",
            "user": ["01", "02", "01"],
            "condition": ["matched", "matched", "new_session"],
            "true_location": ["A-1", "A-1", "A-1"],
            "pred_location": ["A-1", "B-2", "B-2"],
            "true_position": ["A-1", "A-1", "A-1"],
            "pred_position": ["A-1", "B-2", "B-2"],
            "true_room": [1, 1, 1],
            "pred_room": [1, 2, 2],
            "distance_error": [0.0, 1.5, 1.5],
        }
    )
    table = condition_metrics(predictions, session_users=SESSION_USERS).set_index("condition")

    assert list(table.index) == ["matched", "matched_session", "new_session"]
    assert table.loc["matched", "position_accuracy"] == pytest.approx(0.5)
    assert table.loc["matched_session", "position_accuracy"] == pytest.approx(1.0)
    assert table.loc["new_session", "position_accuracy"] == pytest.approx(0.0)
    summary = condition_summary(table.reset_index())
    assert summary["n_folds"].eq(1).all()


def test_mixed_ml_and_cnn_predictions_keep_the_ml_rows() -> None:
    """ML rows have no seed (NaN once concatenated with CNN rows); they must not be dropped."""
    ml = _resolution_predictions()
    cnn = _resolution_predictions().assign(model="CNN", seed=42)
    mixed = pd.concat([ml, cnn], ignore_index=True)

    metrics = condition_metrics(mixed, session_users=SESSION_USERS)
    resolution = resolution_accuracy(mixed, session_users=SESSION_USERS)

    assert set(metrics["model"]) == {"RF", "CNN"}
    assert set(resolution["model"]) == {"RF", "CNN"}
    assert set(condition_summary(metrics)["model"]) == {"RF", "CNN"}


@pytest.mark.parametrize("split", ["generalization", "generalization_random"])
def test_generalization_run_ids_round_trip(split: str) -> None:
    run_id = make_run_id(
        family="ml",
        model="RF",
        band="Fusion",
        split=split,
        normalization="empty_baseline",
        baseline_scope="per_session",
        seed=42,
        config={"split": split},
    )
    assert parse_run_id(run_id)["split"] == split


def _resolution_predictions() -> pd.DataFrame:
    """One fold: exact hit, 1 m miss, diagonal miss, and a far miss in another room."""
    true = ["B-2", "B-2", "B-2", "B-2"]
    pred = ["B-2", "B-3", "C-3", "F-13"]
    return pd.DataFrame(
        {
            "model": "RF",
            "dataset": "Fusion",
            "train_split": "block",
            "fold": "03",
            "user": "01",
            "condition": "new_session",
            "true_location": true,
            "pred_location": pred,
            "true_room": [room_label_for_location(location) for location in true],
            "pred_room": [room_label_for_location(location) for location in pred],
            "distance_error": [
                location_distance_error(t, p) for t, p in zip(true, pred, strict=True)
            ],
        }
    )


def test_resolution_accuracy_counts_each_tolerance() -> None:
    table = resolution_accuracy(_resolution_predictions())
    row = table.iloc[0]

    assert row["exact"] == pytest.approx(0.25)
    assert row["≤1 m"] == pytest.approx(0.50)
    assert row["≤√2 m"] == pytest.approx(0.75)  # the diagonal neighbour counts
    assert row["≤2 m"] == pytest.approx(0.75)
    assert row["room"] == pytest.approx(0.75)


def test_usable_resolution_is_the_finest_level_reaching_the_target() -> None:
    summary = resolution_summary(resolution_accuracy(_resolution_predictions()))
    assert usable_resolution(summary, target=0.5)["usable_level"].item() == "≤1 m"
    assert usable_resolution(summary, target=0.9)["usable_level"].item() is None


def test_chance_resolution_grows_with_the_tolerance() -> None:
    # Guessing among B-2 (the true position), B-3 (1 m), C-3 (diagonal), F-13 (far).
    guesses = ["B-2", "B-3", "C-3", "F-13"]
    chance = chance_resolution(_resolution_predictions(), positions=guesses)
    assert list(chance.index) == list(RESOLUTION_LEVELS)
    assert chance["exact"] == pytest.approx(0.25)
    assert chance["≤1 m"] == pytest.approx(0.50)
    assert chance["≤√2 m"] == pytest.approx(0.75)
    assert chance["room"] == pytest.approx(0.75)

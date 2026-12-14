from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib as mpl

mpl.use("Agg")

import numpy as np
import pandas as pd
import pytest

from utils.config import ROOM_ANCHOR_PAIRS
from utils.domain_shift import (
    ablation_rank_agreement,
    anchor_ablation_stability,
    anchor_variants,
    chance_distance_errors,
    esp_position_shift,
    fingerprint_stability,
    pairwise_time_space_table,
    partial_spearman,
    position_scores,
    prediction_flow,
    schedule_correlations,
    schedule_performance_table,
    select_case_positions,
    stability_summary,
    time_space_correlations,
    top_destinations,
)
from utils.plots import (
    plot_case_destinations,
    plot_error_cdf_with_chance,
    plot_esp_position_heatmap,
    plot_floor_plan_flow,
    plot_floor_plan_order,
    plot_floor_plan_panels,
    plot_position_dumbbell,
    plot_rank_agreement,
    plot_schedule_vs_error,
    plot_time_vs_space,
)

if TYPE_CHECKING:
    from pathlib import Path

LOCATIONS = ("A-1", "C-3", "E-5", "B-11", "C-13", "F-12")  # rooms 1, 1, 1, 2, 2, 3
USERS = ("01", "03")
N_WINDOWS = 20
N_TRAIN = 14
ESPS = ("esp_01", "esp_11")
N_SUBCARRIERS = 4


def _templates(seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {location: rng.normal(size=len(ESPS) * N_SUBCARRIERS) * 3 for location in LOCATIONS}


def _features(*, swap: tuple[str, str] | None = None) -> pd.DataFrame:
    """Trial 02 repeats trial 01, except that ``swap`` exchanges two positions' templates."""
    templates = _templates()
    rng = np.random.default_rng(1)
    columns = [f"{esp}_mean_sc_{sc:02d}" for esp in ESPS for sc in range(N_SUBCARRIERS)]
    rows = []
    for user in USERS:
        for trial in ("01", "02"):
            for location in LOCATIONS:
                source = location
                if trial == "02" and swap is not None and location in swap:
                    source = swap[1] if location == swap[0] else swap[0]
                for window in range(N_WINDOWS):
                    values = templates[source] + rng.normal(scale=0.05, size=len(columns))
                    rows.append(
                        {
                            "user": user,
                            "trial": trial,
                            "location": location,
                            "group_id": f"{user}_{trial}_{location}",
                            "window_idx": window,
                        }
                        | dict(zip(columns, values, strict=True))
                    )
    return pd.DataFrame(rows)


def _masks(df: pd.DataFrame) -> tuple[pd.Series, dict[str, pd.Series]]:
    first = df["trial"].eq("01")
    train = first & df["window_idx"].lt(N_TRAIN)
    return train, {"within": first & ~train, "cross": df["trial"].eq("02")}


def _predictions() -> pd.DataFrame:
    """Trial 02: A-1 and A-2 (4 windows each) are all predicted as A-1; trial 01 correct."""
    rows = []
    for trial in ("01", "02"):
        for user in ("01", "03"):
            for true in ("A-1", "A-2"):
                for _ in range(2):
                    pred = "A-1" if trial == "02" else true
                    rows.append(
                        {
                            "user": user,
                            "trial": trial,
                            "true_location": true,
                            "pred_location": pred,
                            "distance_error": 0.0 if pred == true else 1.0,
                        }
                    )
    return pd.DataFrame(rows)


def test_position_scores_expose_an_attractor() -> None:
    scores = position_scores(_predictions())
    cross = scores.loc[scores["test_set"].eq("cross") & scores["user"].eq("all")].set_index(
        "location"
    )

    assert cross.loc["A-1", "recall"] == pytest.approx(1.0)
    assert cross.loc["A-1", "precision"] == pytest.approx(0.5)
    assert cross.loc["A-1", "inflation"] == pytest.approx(2.0)
    assert cross.loc["A-1", "f1"] == pytest.approx(2 / 3)
    assert cross.loc["A-2", "recall"] == 0.0
    assert np.isnan(cross.loc["A-2", "precision"])
    assert cross.loc["A-2", "f1"] == 0.0
    assert cross.loc["A-1", "volunteers_ok"] == 2  # noqa: PLR2004
    assert cross.loc["A-2", "volunteers_ok"] == 0
    within = scores.loc[scores["test_set"].eq("within") & scores["user"].eq("all")]
    assert within["f1"].to_numpy() == pytest.approx(1.0)


def test_position_scores_filter_users() -> None:
    scores = position_scores(_predictions(), users=["3"])

    assert set(scores["user"]) == {"all", "03"}
    assert scores["volunteers"].eq(1).all()


def test_prediction_flow_shares_sum_to_one() -> None:
    flow = prediction_flow(_predictions())
    top = top_destinations(flow)

    assert flow.groupby("true_location")["share"].sum().to_numpy() == pytest.approx(1.0)
    assert top.set_index("true_location")["pred_location"].to_dict() == {"A-1": "A-1", "A-2": "A-1"}
    assert flow.set_index("true_location").loc["A-2", "distance"] == pytest.approx(1.0)


def test_chance_distance_errors_cover_every_pair() -> None:
    errors = chance_distance_errors(["A-1", "A-2", "B-1"])

    assert len(errors) == 9  # noqa: PLR2004
    assert sorted(errors)[:3] == [0.0, 0.0, 0.0]


def _case_scores() -> pd.DataFrame:
    locations = ["A-1", "A-2", "A-3", "B-10", "B-11", "B-12", "E-10", "E-11", "E-12"]
    f1 = [0.9, 0.1, 0.0, 0.8, 0.5, 0.0, 0.4, 0.45, 0.0]
    return pd.DataFrame(
        {
            "test_set": "cross",
            "user": "all",
            "location": locations,
            "room": [1, 1, 1, 2, 2, 2, 3, 3, 3],
            "f1": f1,
            "recall": f1,
            "precision": f1,
            "mean_error": np.arange(len(locations), dtype=float),
        }
    )


def test_select_case_positions_spans_groups_and_rooms() -> None:
    cases = select_case_positions(_case_scores(), n=6, candidate_fraction=0.34)

    assert cases["group"].tolist() == ["stable"] * 2 + ["typical"] * 2 + ["unstable"] * 2
    assert cases["location"].tolist()[:2] == ["A-1", "B-10"]
    assert set(cases["room"]) == {1, 2, 3}
    assert cases["location"].is_unique
    pd.testing.assert_frame_equal(
        cases, select_case_positions(_case_scores(), n=6, candidate_fraction=0.34)
    )


def test_select_case_positions_requires_multiple_of_three() -> None:
    with pytest.raises(ValueError, match="multiple"):
        select_case_positions(_case_scores(), n=4)


def test_fingerprint_stability_identical_sessions_stay_home() -> None:
    df = _features()
    train, tests = _masks(df)
    result = fingerprint_stability(df, train_mask=train, test_masks=tests, pca_components=6)
    positions = result["positions"]
    pooled = positions.loc[positions["user"].eq("all")]

    assert pooled["home_score"].to_numpy() == pytest.approx(1.0)
    assert pooled["displacement_ratio"].max() < 0.2  # noqa: PLR2004
    assert set(result["coords"]["set"]) == {"train", "within", "cross"}
    summary = stability_summary(positions)
    assert summary["test_set"].tolist() == ["within", "cross"]
    assert summary["ratio_above_1"].to_numpy() == pytest.approx(0.0)
    scores = position_scores(result["predictions"])
    assert scores["f1"].to_numpy() == pytest.approx(1.0)


def test_fingerprint_stability_detects_swapped_positions() -> None:
    df = _features(swap=("A-1", "C-3"))
    train, tests = _masks(df)
    positions = fingerprint_stability(df, train_mask=train, test_masks=tests, pca_components=6)[
        "positions"
    ]
    cross = positions.loc[positions["user"].eq("all") & positions["test_set"].eq("cross")]
    cross = cross.set_index("location")

    assert cross.loc[["A-1", "C-3"], "home_score"].to_numpy() == pytest.approx(0.0)
    assert (cross.loc[["A-1", "C-3"], "displacement_ratio"] > 1).all()
    assert cross.loc[["E-5", "F-12"], "home_score"].to_numpy() == pytest.approx(1.0)


def test_anchor_ablation_and_esp_shift_run_on_subsets() -> None:
    df = _features(swap=("A-1", "C-3"))
    train, tests = _masks(df)
    variants = {"All ESPs": list(ESPS), "only 01": ["esp_01"], "only 11": ["esp_11"]}
    ablation = anchor_ablation_stability(
        df, train_mask=train, test_masks=tests, variants=variants, pca_components=3
    )
    agreement = ablation_rank_agreement(ablation)
    shift = esp_position_shift(df, train_mask=train, test_masks=tests)

    assert agreement.set_index("variant").loc["All ESPs", "home_score_rho"] == pytest.approx(1.0)
    assert set(ablation["variant"]) == set(variants)
    assert set(shift["esp"]) == set(ESPS)
    swapped = shift.loc[shift["location"].isin(["A-1", "C-3"]), "ratio"]
    kept = shift.loc[shift["location"].isin(["E-5", "F-12"]), "ratio"]
    assert swapped.min() > kept.max()


def test_anchor_variants_leave_one_pair_out() -> None:
    variants = anchor_variants(ROOM_ANCHOR_PAIRS)

    assert len(variants) == 1 + 9 + 2
    assert len(variants["All ESPs"]) == 19  # noqa: PLR2004
    assert "esp_07" not in variants["without 07+17"]
    assert "esp_17" not in variants["without 07+17"]
    assert len(variants["without 07+17"]) == 17  # noqa: PLR2004


def test_partial_spearman_removes_a_shared_driver() -> None:
    rng = np.random.default_rng(0)
    driver = pd.Series(rng.normal(size=400))
    x = driver + rng.normal(scale=0.3, size=400)
    y = driver + rng.normal(scale=0.3, size=400)

    assert abs(partial_spearman(x, y, driver)) < 0.15  # noqa: PLR2004
    assert partial_spearman(x, x + rng.normal(scale=0.01, size=400), driver) > 0.5  # noqa: PLR2004


def _schedule() -> pd.DataFrame:
    rows = []
    for user in USERS:
        for trial in ("01", "02"):
            for order, location in enumerate(LOCATIONS, start=1):
                rows.append(
                    {
                        "user": user,
                        "trial": trial,
                        "location": location,
                        "start": pd.Timestamp("2000-06-10 10:00") + pd.Timedelta(minutes=order),
                        "order": order,
                        "minutes_to_z0": float(len(LOCATIONS) + 1 - order),
                        "after_break": False,
                        "after_z0": False,
                        "same_day_as_z0": True,
                        "minutes_from_start": float(order - 1),
                        "date": "10-06",
                    }
                )
    return pd.DataFrame(rows)


def test_time_space_and_schedule_tables() -> None:
    df = _features()
    train, tests = _masks(df)
    result = fingerprint_stability(df, train_mask=train, test_masks=tests, pca_components=6)
    pairs = pairwise_time_space_table(result["coords"], _schedule(), trial="01")
    correlations = time_space_correlations(pairs)
    n_pairs = len(LOCATIONS) * (len(LOCATIONS) - 1) // 2

    assert len(pairs) == len(USERS) * n_pairs
    assert pairs["minutes_apart"].min() == pytest.approx(1.0)
    assert correlations["user"].tolist() == ["all", *USERS]

    scores = position_scores(result["predictions"])
    table = schedule_performance_table(scores, _schedule())
    assert {"minutes_to_z0_t01", "order_t02", "after_break_t02"} <= set(table.columns)
    assert len(table) == len(USERS) * len(LOCATIONS)
    rho = schedule_correlations(table, metrics=("mean_error",))
    assert set(rho["user"]) == {"all", *USERS}


def test_position_plots_save(tmp_path: Path) -> None:
    df = _features(swap=("A-1", "C-3"))
    train, tests = _masks(df)
    result = fingerprint_stability(df, train_mask=train, test_masks=tests, pca_components=6)
    scores = position_scores(result["predictions"])
    cross = scores.loc[scores["user"].eq("all") & scores["test_set"].eq("cross")]
    values = cross.set_index("location")["f1"]
    flow = prediction_flow(result["predictions"])
    cases = select_case_positions(scores, n=3)
    shift = esp_position_shift(df, train_mask=train, test_masks=tests)
    schedule = _schedule()
    pairs = pairwise_time_space_table(result["coords"], schedule)
    variants = {"All ESPs": list(ESPS), "only 01": ["esp_01"]}
    agreement = ablation_rank_agreement(
        anchor_ablation_stability(
            df, train_mask=train, test_masks=tests, variants=variants, pca_components=3
        )
    )

    plot_floor_plan_panels(
        {"Same": values, "Next": values},
        label="F1",
        texts={"Same": values.map("{:.1f}".format)},
        save_path=tmp_path / "panels.pdf",
        show=False,
    )
    plot_floor_plan_order(schedule, users=USERS, save_path=tmp_path / "order.pdf", show=False)
    plot_position_dumbbell(scores, save_path=tmp_path / "dumbbell.pdf", show=False)
    plot_error_cdf_with_chance(
        {"Next": result["predictions"]["distance_error"].to_numpy()},
        chance=chance_distance_errors(LOCATIONS),
        save_path=tmp_path / "cdf.pdf",
        show=False,
    )
    plot_floor_plan_flow(
        {"NC": top_destinations(flow)},
        inflation={"NC": cross.set_index("location")["inflation"]},
        save_path=tmp_path / "flow.pdf",
        show=False,
    )
    plot_case_destinations(flow, cases, save_path=tmp_path / "cases.pdf", show=False)
    plot_esp_position_heatmap(
        shift,
        location_order=list(LOCATIONS),
        room_anchor_pairs={"Room 1": [("esp_01", "esp_11")]},
        save_path=tmp_path / "heatmap.pdf",
        show=False,
    )
    plot_rank_agreement(
        agreement,
        columns={"home_score_rho": "Home score"},
        save_path=tmp_path / "agreement.pdf",
        show=False,
    )
    plot_time_vs_space(
        pairs,
        correlations=time_space_correlations(pairs),
        save_path=tmp_path / "time.pdf",
        show=False,
    )
    plot_schedule_vs_error(
        schedule_performance_table(scores, schedule),
        timings={"minutes_to_z0_t01": "Minutes before Z-0 (T01)"},
        save_path=tmp_path / "schedule.pdf",
        show=False,
    )

    assert len(list(tmp_path.glob("*.pdf"))) == 10  # noqa: PLR2004

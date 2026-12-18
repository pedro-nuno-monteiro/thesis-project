"""Generalization protocol: one model per held-out volunteer, tested under four conditions.

For each volunteer ``u`` (one fold), a single model is trained on the Trial-01 training
windows of every other volunteer and tested on:

- ``matched``: the held-out Trial-01 windows of the training volunteers (same people,
  same session);
- ``new_session``: Trial 02 of the training volunteers (same people, next session);
- ``new_person``: ``u``'s Trial 01 (a person never seen, same session);
- ``new_person_session``: ``u``'s Trial 02 (both changed).

Every condition of one fold is scored on the same trained model, so the gaps between
conditions reflect the condition alone. The training windows are split from the training
volunteers' Trial 01 either by temporal blocks (``block``, the evaluation protocol) or at
random (``random``, the optimistic reference that leaks adjacent windows).
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from utils.cache import (
    load_predictions,
    make_run_id,
    prediction_cache_metadata,
    save_predictions,
    training_not_allowed,
)
from utils.ML.ml_pipeline import (
    _normalized_trial_values,
    _normalized_user_values,
    _split_dataframe_by_blocks,
    _window_identity_fingerprint,
    feature_columns,
)
from utils.ML.models import build_estimator
from utils.results import (
    build_global_predictions_dataframe,
    build_run_row,
    compute_localization_metrics,
    location_distance_error,
    room_label_for_location,
    upsert_fold_rows,
    upsert_run,
    write_run_manifest,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

TrainSplit = Literal["block", "random"]

CONDITIONS = ("matched", "new_session", "new_person", "new_person_session")
CONDITION_LABELS = {
    "matched": "Matched",
    "matched_session": "Matched (session volunteers)",
    "new_session": "New session",
    "new_person": "New person",
    "new_person_session": "New person + session",
}
# Reporting order: ``matched_session`` restricts ``matched`` to the volunteers recorded
# in both sessions, i.e. the same people as in ``new_session``.
REPORT_CONDITIONS = (
    "matched",
    "matched_session",
    "new_session",
    "new_person",
    "new_person_session",
)
TRAIN_SPLITS: tuple[TrainSplit, ...] = ("block", "random")
RUN_SPLIT_NAMES = {"block": "generalization", "random": "generalization_random"}
TRAINING_TRIAL = "01"
NEXT_TRIAL = "02"
SUMMARY_METRICS = ("position_accuracy", "macro_f1", "room_accuracy", "mean_distance_error")


def generalization_folds(df: pd.DataFrame) -> list[str]:
    """Held-out volunteers, one fold each: every volunteer with Trial-01 windows."""
    trials = _normalized_trial_values(df["trial"])
    return sorted(_normalized_user_values(df.loc[trials == TRAINING_TRIAL, "user"]).unique())


def split_generalization(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    held_out_user: str,
    train_split: TrainSplit = "block",
    test_size: float,
    random_state: int,
    n_blocks: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Training windows and the labelled test windows (``condition`` column) of one fold."""
    if not df.index.is_unique:
        msg = "split_generalization needs a unique DataFrame index."
        raise ValueError(msg)
    users = _normalized_user_values(df["user"])
    trials = _normalized_trial_values(df["trial"])
    held_out = str(held_out_user).zfill(2)
    if not (users == held_out).any():
        msg = f"Held-out volunteer {held_out!r} has no windows."
        raise ValueError(msg)

    seen = users != held_out
    first, second = trials == TRAINING_TRIAL, trials == NEXT_TRIAL
    pool = df.loc[seen & first]
    if train_split == "block":
        train_df, matched = _split_dataframe_by_blocks(
            pool, test_size=test_size, random_state=random_state, n_blocks=n_blocks
        )
    elif train_split == "random":
        train_df, matched = train_test_split(
            pool, test_size=test_size, random_state=random_state, stratify=pool["location"]
        )
    else:
        msg = f"Unknown train_split {train_split!r}; expected one of {TRAIN_SPLITS}."
        raise ValueError(msg)

    test_sets = {
        "matched": matched,
        "new_session": df.loc[seen & second],
        "new_person": df.loc[~seen & first],
        "new_person_session": df.loc[~seen & second],
    }
    test_df = pd.concat(
        [frame.assign(condition=name) for name, frame in test_sets.items() if not frame.empty]
    )
    _check_split(train_df, test_df, held_out=held_out)
    return train_df.copy(), test_df


def _check_split(train_df: pd.DataFrame, test_df: pd.DataFrame, *, held_out: str) -> None:
    """Fail loudly if a fold breaks the protocol."""
    train_users = set(_normalized_user_values(train_df["user"]))
    if held_out in train_users:
        msg = f"Held-out volunteer {held_out} is in the training set."
        raise AssertionError(msg)
    if not (_normalized_trial_values(train_df["trial"]) == TRAINING_TRIAL).all():
        msg = "A non-Trial-01 window is in the training set."
        raise AssertionError(msg)
    if not train_df.index.intersection(test_df.index).empty:
        msg = "A window is in both the training and the test set."
        raise AssertionError(msg)
    if test_df.index.has_duplicates:
        msg = "A test window belongs to more than one condition."
        raise AssertionError(msg)
    test_users = _normalized_user_values(test_df["user"])
    known = test_df["condition"].isin(("matched", "new_session"))
    if not set(test_users[known]) <= train_users:
        msg = "A matched/new-session window comes from a volunteer not in training."
        raise AssertionError(msg)
    if not (test_users[~known] == held_out).all():
        msg = "A new-person window comes from a volunteer seen in training."
        raise AssertionError(msg)


def run_generalization(  # noqa: PLR0913
    feature_dataframes: dict[str, pd.DataFrame],
    *,
    models: tuple[str, ...],
    bands: tuple[str, ...],
    params_lookup: dict[tuple[str, str], dict[str, Any]],
    train_splits: tuple[TrainSplit, ...] = TRAIN_SPLITS,
    test_size: float,
    random_state: int,
    n_blocks: int,
    n_jobs: int,
    results_dir: Path,
    preproc_opts: dict[str, Any],
    feat_opts: dict[str, Any],
    force_retrain: bool = False,
    allow_training: bool = True,
) -> pd.DataFrame:
    """Run (or reload) every model x band x training split, all folds; return predictions.

    The returned table has one row per test window and fold, with ``fold`` (the held-out
    volunteer), ``condition`` and ``train_split`` columns. Per-fold predictions are cached
    as parquet, so a rerun only trains what is missing; with ``allow_training=False`` a
    missing fold raises :class:`~utils.cache.TrainingNotAllowedError` instead. A run that
    is only reloaded keeps its registry rows as they are.
    """
    check_training_flags(force_retrain=force_retrain, allow_training=allow_training)
    runs = []
    for band in bands:
        for model in models:
            for train_split in train_splits:
                runs.append(  # noqa: PERF401
                    _run_one(
                        feature_dataframes[band],
                        band=band,
                        model=model.upper(),
                        params=params_lookup[(model, band)],
                        train_split=train_split,
                        split_kwargs={
                            "test_size": test_size,
                            "random_state": random_state,
                            "n_blocks": n_blocks,
                        },
                        n_jobs=n_jobs,
                        results_dir=results_dir,
                        preproc_opts=preproc_opts,
                        feat_opts=feat_opts,
                        force_retrain=force_retrain,
                        allow_training=allow_training,
                    )
                )
    return pd.concat(runs, ignore_index=True)


def check_training_flags(*, force_retrain: bool, allow_training: bool) -> None:
    """Reject ``force_retrain`` with training switched off."""
    if force_retrain and not allow_training:
        msg = "force_retrain=True needs allow_training=True."
        raise ValueError(msg)


def run_is_recorded(run_id: str, results_dir: Path) -> bool:
    """Whether ``runs.csv`` and ``runs_folds.csv`` both already hold rows for ``run_id``."""
    for name in ("runs.csv", "runs_folds.csv"):
        path = results_dir / name
        if not path.exists() or run_id not in set(pd.read_csv(path, usecols=["run_id"])["run_id"]):
            return False
    return True


def _run_one(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    band: str,
    model: str,
    params: dict[str, Any],
    train_split: TrainSplit,
    split_kwargs: dict[str, Any],
    n_jobs: int,
    results_dir: Path,
    preproc_opts: dict[str, Any],
    feat_opts: dict[str, Any],
    force_retrain: bool,
    allow_training: bool,
) -> pd.DataFrame:
    """All folds of one model x band x training split, with its registry rows."""
    split_name = RUN_SPLIT_NAMES[train_split]
    seed = None if model == "KNN" else int(split_kwargs["random_state"])
    config = {
        "preproc_opts": preproc_opts,
        "feat_opts": feat_opts,
        "model_params": params,
        "seed": seed,
        "split_params": {**split_kwargs, "train_split": train_split},
    }
    run_id = make_run_id(
        family="ml",
        model=model,
        band=band,
        split=split_name,
        normalization=str(preproc_opts.get("normalization", "none")),
        baseline_scope=preproc_opts.get("baseline_scope"),
        seed=seed,
        config=config,
    )
    write_run_manifest(run_id, config, results_root=results_dir)

    folds, n_train, trained = [], 0, False
    for held_out in generalization_folds(df):
        train_df, test_df = split_generalization(
            df, held_out_user=held_out, train_split=train_split, **split_kwargs
        )
        n_train += len(train_df)
        predictions, fold_trained = _fold_predictions(
            train_df,
            test_df,
            band=band,
            model=model,
            params=params,
            split_name=split_name,
            fold=held_out,
            run_id=run_id,
            random_state=int(split_kwargs["random_state"]),
            n_jobs=n_jobs,
            results_dir=results_dir,
            force_retrain=force_retrain,
            allow_training=allow_training,
        )
        trained |= fold_trained
        folds.append(predictions.assign(fold=held_out, train_split=train_split))
    predictions = pd.concat(folds, ignore_index=True)
    if trained or not run_is_recorded(run_id, results_dir):
        record_run(
            run_id,
            predictions,
            params=params,
            preproc_opts=preproc_opts,
            feat_opts=feat_opts,
            n_train=n_train,
            results_dir=results_dir,
        )
    return predictions


def record_run(  # noqa: PLR0913
    run_id: str,
    predictions: pd.DataFrame,
    *,
    params: dict[str, Any],
    preproc_opts: dict[str, Any],
    feat_opts: dict[str, Any],
    n_train: int,
    results_dir: Path,
    device: str = "cpu",
) -> None:
    """Write one run's fold x condition rows (``runs_folds.csv``) and its ``runs.csv`` row."""
    fold_metrics = condition_metrics(predictions)
    upsert_fold_rows(
        [
            {
                "run_id": run_id,
                "fold": f"{row['fold']}-{row['condition']}",
                "held_out_user": row["fold"],
                "n_test_windows": row["n_windows"],
                **row.drop(["fold", "condition", "n_windows"]).to_dict(),
            }
            for _, row in fold_metrics.drop(
                columns=["model", "dataset", "train_split", "seed"], errors="ignore"
            ).iterrows()
        ],
        results_root=results_dir,
    )
    summary = condition_summary(fold_metrics)
    run_metrics = {
        f"{row['condition']}_{metric}_mean": row[f"{metric}_mean"]
        for _, row in summary.iterrows()
        for metric in SUMMARY_METRICS
    }
    run_metrics["n_folds"] = predictions["fold"].nunique()
    upsert_run(
        build_run_row(
            run_id=run_id,
            preproc_opts=preproc_opts,
            feat_opts=feat_opts,
            hyperparameters=params,
            metrics=run_metrics,
            trials_used=[TRAINING_TRIAL, NEXT_TRIAL],
            n_train=n_train,
            n_test=len(predictions),
            n_classes=predictions["true_location"].nunique(),
            device=device,
        ),
        hyperparameter_columns=params.keys(),
        results_root=results_dir,
    )


def _fold_predictions(  # noqa: PLR0913
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    band: str,
    model: str,
    params: dict[str, Any],
    split_name: str,
    fold: str,
    run_id: str,
    random_state: int,
    n_jobs: int,
    results_dir: Path,
    force_retrain: bool,
    allow_training: bool,
) -> tuple[pd.DataFrame, bool]:
    """Train one model on ``train_df`` and predict every test condition (or reload).

    Returns the predictions and whether the model was trained (False = reloaded).
    """
    metadata = prediction_cache_metadata(
        model=model,
        band=band,
        split_mode=split_name,
        params=params,
        fold=fold,
        random_state=random_state,
        train_fingerprint=_window_identity_fingerprint(train_df),
        test_fingerprint=_window_identity_fingerprint(test_df),
    )
    cache = {"fold": fold, "run_id": run_id}
    if not force_retrain:
        cached = load_predictions(
            results_dir, model, band, split_name, expected_metadata=metadata, **cache
        )
        if cached is not None:
            return cached, False
    if not allow_training:
        raise training_not_allowed(run_id, fold)

    columns = feature_columns(train_df.drop(columns="condition", errors="ignore"))
    estimator = build_estimator(model, params, random_state, n_jobs)
    started = time.perf_counter()
    estimator.fit(train_df[columns], train_df["location"].astype(str))
    print(f"[{run_id}] fold {fold}: fit {time.perf_counter() - started:.1f}s")
    predictions = build_global_predictions_dataframe(
        test_df,
        estimator.predict(test_df[columns]),
        dataset_name=band,
        model_name=model,
        split_mode=split_name,
    )
    predictions["condition"] = test_df["condition"].to_numpy()
    save_predictions(predictions, results_dir, model, band, split_name, metadata=metadata, **cache)
    return predictions, True


def condition_metrics(
    predictions: pd.DataFrame,
    *,
    session_users: tuple[str, ...] = ("01", "03", "05"),
) -> pd.DataFrame:
    """Localization metrics per model x band x training split x fold x condition.

    Adds ``matched_session``: the ``matched`` windows of ``session_users`` only.
    """
    frame = with_matched_session(predictions, session_users=session_users)
    keys = ["model", "dataset", "train_split", *_seed_key(frame), "fold", "condition"]
    rows = [
        {
            **dict(zip(keys, key, strict=True)),
            "n_windows": len(group),
            **compute_localization_metrics(group),
        }
        for key, group in frame.groupby(keys, sort=False, dropna=False)
    ]
    table = pd.DataFrame(rows)
    order = pd.Categorical(table["condition"], categories=REPORT_CONDITIONS, ordered=True)
    return table.assign(condition=order).sort_values(keys, kind="stable", ignore_index=True)


def with_matched_session(
    predictions: pd.DataFrame, *, session_users: tuple[str, ...] = ("01", "03", "05")
) -> pd.DataFrame:
    """Append the ``matched`` windows of ``session_users`` again as ``matched_session``."""
    users = _normalized_user_values(predictions["user"])
    matched_session = predictions.loc[
        predictions["condition"].eq("matched") & users.isin(session_users)
    ].assign(condition="matched_session")
    return pd.concat([predictions, matched_session], ignore_index=True)


def _seed_key(frame: pd.DataFrame) -> list[str]:
    """``["seed"]`` for multi-seed (CNN) predictions, else nothing.

    The seed is empty (NaN) for the ML rows of mixed ML + CNN predictions, so groupings
    on it must keep NaN keys (``dropna=False``).
    """
    return ["seed"] if "seed" in frame else []


def condition_summary(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD per model x band x training split x condition.

    The spread is over folds (and over seeds too, for the CNNs: one row per fold x seed).
    """
    keys = ["model", "dataset", "train_split", "condition"]
    metrics = [name for name in SUMMARY_METRICS if name in fold_metrics]
    grouped = fold_metrics.groupby(keys, observed=True, sort=True)[metrics]
    summary = grouped.agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_folds"] = fold_metrics.groupby(keys, observed=True, sort=True)["fold"].nunique()
    return summary.reset_index()


# ---------------------------------------------------------------------------
# Resolution that survives: accuracy at increasing error tolerances
# ---------------------------------------------------------------------------

# Error tolerances in metres (reference points are ~1 m apart): exact position, an
# adjacent point, a diagonal neighbour, two points away. "room" = correct room.
TOLERANCES = {"exact": 0.0, "≤1 m": 1.0, "≤√2 m": math.sqrt(2.0), "≤2 m": 2.0}
RESOLUTION_LEVELS = (*TOLERANCES, "room")
_TOLERANCE_SLACK = 1e-9  # float slack: sqrt(2) distances must count as <= sqrt(2)


def resolution_accuracy(
    predictions: pd.DataFrame, *, session_users: tuple[str, ...] = ("01", "03", "05")
) -> pd.DataFrame:
    """Share of windows within each tolerance (and in the right room), per fold x condition."""
    predictions = with_matched_session(predictions, session_users=session_users)
    keys = ["model", "dataset", "train_split", *_seed_key(predictions), "fold", "condition"]
    errors = pd.to_numeric(predictions["distance_error"], errors="coerce")
    hits = pd.DataFrame(
        {level: errors.le(tolerance + _TOLERANCE_SLACK) for level, tolerance in TOLERANCES.items()}
    )
    hits["room"] = predictions["true_room"].astype(str).eq(predictions["pred_room"].astype(str))
    hits[keys] = predictions[keys]
    table = (
        hits.groupby(keys, sort=False, dropna=False)[list(RESOLUTION_LEVELS)].mean().reset_index()
    )
    order = pd.Categorical(table["condition"], categories=REPORT_CONDITIONS, ordered=True)
    return table.assign(condition=order).sort_values(keys, kind="stable", ignore_index=True)


def resolution_summary(fold_table: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD over folds (x seeds), long format: one row per level."""
    keys = ["model", "dataset", "train_split", "condition"]
    long = fold_table.melt(
        id_vars=[column for column in fold_table if column not in RESOLUTION_LEVELS],
        value_vars=list(RESOLUTION_LEVELS),
        var_name="level",
        value_name="accuracy",
    )
    summary = (
        long.groupby([*keys, "level"], observed=True, sort=False)["accuracy"]
        .agg(["mean", "std"])
        .reset_index()
    )
    level = pd.Categorical(summary["level"], categories=RESOLUTION_LEVELS, ordered=True)
    return summary.assign(level=level).sort_values([*keys, "level"], ignore_index=True)


def chance_resolution(
    predictions: pd.DataFrame, *, positions: Sequence[str] | None = None
) -> pd.Series:
    """Resolution accuracy of a uniform random guess over ``positions``.

    ``positions`` defaults to every position tested in ``predictions`` (all 52 here). For
    each test window, the share of the positions that would count as a hit at each level;
    averaged over the test windows (so it follows the tested positions).
    """
    tested = sorted(predictions["true_location"].astype(str).unique())
    positions = sorted(positions) if positions is not None else tested
    rooms = {position: room_label_for_location(position) for position in positions}
    per_position = pd.DataFrame(
        {
            level: [
                np.mean(
                    [
                        location_distance_error(true, guess) <= tolerance + _TOLERANCE_SLACK
                        for guess in positions
                    ]
                )
                for true in tested
            ]
            for level, tolerance in TOLERANCES.items()
        },
        index=tested,
    )
    rooms.update({position: room_label_for_location(position) for position in tested})
    per_position["room"] = [
        np.mean([rooms[guess] == rooms[true] for guess in positions]) for true in tested
    ]
    weights = predictions["true_location"].astype(str).value_counts(normalize=True)
    return per_position.mul(weights, axis=0).sum().rename("chance")


def usable_resolution(summary: pd.DataFrame, *, target: float = 0.8) -> pd.DataFrame:
    """Finest level whose mean accuracy reaches ``target``, per model x band x condition.

    ``None`` when even the room level stays below the target.
    """
    keys = ["model", "dataset", "train_split", "condition"]
    reached = summary.loc[summary["mean"] >= target]
    finest = reached.sort_values("level").groupby(keys, observed=True)["level"].first()
    table = summary[keys].drop_duplicates().set_index(keys)
    table["usable_level"] = finest.reindex(table.index).astype(object)
    table["usable_level"] = table["usable_level"].where(table["usable_level"].notna(), None)
    return table.reset_index()


# ---------------------------------------------------------------------------
# Notebook helpers
# ---------------------------------------------------------------------------


def fold_overview(df: pd.DataFrame, **split_kwargs: float) -> pd.DataFrame:
    """Windows per fold (held-out volunteer) and condition, with the training size."""
    rows = []
    for held_out in generalization_folds(df):
        train_df, test_df = split_generalization(df, held_out_user=held_out, **split_kwargs)
        counts = test_df["condition"].value_counts()
        rows.append({"held_out": held_out, "train": len(train_df), **counts.to_dict()})
    return pd.DataFrame(rows).set_index("held_out").reindex(columns=["train", *CONDITIONS])


def mean_sd_table(
    summary: pd.DataFrame,
    *,
    metric: str = "position_accuracy",
    index: tuple[str, ...] = ("dataset", "model"),
    digits: int = 2,
) -> pd.DataFrame:
    """``condition_summary`` as text cells "mean ± SD", conditions as columns."""
    cells = summary.assign(
        cell=summary[f"{metric}_mean"].map(f"{{:.{digits}f}}".format)
        + " ± "
        + summary[f"{metric}_std"].map(f"{{:.{digits}f}}".format)
    )
    table = cells.pivot_table(
        index=list(index), columns="condition", values="cell", aggfunc="first", observed=True
    )
    return table.rename(columns=CONDITION_LABELS)


def best_model(
    summary: pd.DataFrame,
    *,
    candidates: tuple[str, ...],
    band: str,
    metric: str = "position_accuracy",
) -> str:
    """Model of ``candidates`` with the highest mean ``metric`` over the shifted conditions."""
    shifted = summary.loc[
        summary["model"].isin(candidates)
        & summary["dataset"].eq(band)
        & summary["train_split"].eq("block")
        & summary["condition"].isin(("new_session", "new_person", "new_person_session"))
    ]
    return str(shifted.groupby("model")[f"{metric}_mean"].mean().idxmax())


def position_predictions(
    predictions: pd.DataFrame,
    *,
    model: str,
    band: str,
    session_users: tuple[str, ...] = ("01", "03", "05"),
    seed: int | None = None,
) -> pd.DataFrame:
    """Same-session vs next-session windows of one model, for the per-position analyses.

    The session volunteers' ``matched`` (Trial 01) and ``new_session`` (Trial 02) windows
    of the block-trained model, pooled over the folds in which those volunteers were
    trained on. The per-position functions read Trial 01 as the same session and Trial 02
    as the next session. ``seed`` picks one CNN seed (default: the first).
    """
    rows = predictions.loc[
        predictions["model"].eq(model)
        & predictions["dataset"].eq(band)
        & predictions["train_split"].eq("block")
        & predictions["condition"].isin(("matched", "new_session"))
        & _normalized_user_values(predictions["user"]).isin(session_users)
    ]
    if "seed" in rows and rows["seed"].notna().any():
        chosen = seed if seed is not None else int(rows["seed"].dropna().min())
        rows = rows.loc[rows["seed"].eq(chosen)]
    return rows.reset_index(drop=True)

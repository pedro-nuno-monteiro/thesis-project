"""CNN side of the generalization protocol (see ``utils.generalization``).

Same folds and test conditions as the ML models: one CNN per held-out volunteer and seed,
trained on the training volunteers' Trial-01 training blocks, tested on every condition.
Early stopping uses a block split of those training windows (as in ``block`` and
``cross_session``), so no test volunteer or session is seen during training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from utils.cache import make_run_id
from utils.DL.dl_pipeline import (
    _train_predict_fold,
    _window_pairs,
    assert_window_identity,
    build_frequency_window_arrays,
    resolve_dl_architecture,
    set_reproducible_seeds,
)
from utils.generalization import (
    RUN_SPLIT_NAMES,
    check_training_flags,
    generalization_folds,
    record_run,
    run_is_recorded,
    split_generalization,
)
from utils.ML.ml_pipeline import split_dataframe
from utils.results import write_run_manifest

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import torch
    from sklearn.preprocessing import LabelEncoder
    from torch import nn

ARCHITECTURES = {"CNN": "band_branch", "CNN_room": "room_stacked"}
SPLIT_NAME = RUN_SPLIT_NAMES["block"]


def load_window_arrays(  # noqa: PLR0913
    processed_magnitude_data: dict[str, Any],
    *,
    band: str,
    architecture: str,
    feat_opts: dict[str, Any],
    preproc_opts: dict[str, Any],
    params: dict[str, Any],
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Load (or build and cache) the raw-window arrays and metadata of one band."""
    window_opts = {
        "window_size": int(feat_opts["window_size"]),
        "overlap_size": int(feat_opts["overlap_size"]),
        "require_all_esps": bool(feat_opts["require_all_esps"]),
        "preproc_opts": preproc_opts,
    }
    build_arrays, _, _ = resolve_dl_architecture(architecture, band)
    if architecture == "band_branch":
        return build_arrays(processed_magnitude_data, band, **window_opts)
    # The room representation is derived from the Fusion windows' metadata.
    _, fusion_meta = build_frequency_window_arrays(
        processed_magnitude_data, "Fusion", **window_opts
    )
    return build_arrays(
        processed_magnitude_data, fusion_meta=fusion_meta, model_params=params, **window_opts
    )


def run_dl_generalization(  # noqa: PLR0913
    arrays: dict[str, np.ndarray],
    meta: pd.DataFrame,
    feature_df: pd.DataFrame,
    *,
    band: str,
    architecture: str,
    label_encoder: LabelEncoder,
    device: torch.device,
    params: dict[str, Any],
    seeds: tuple[int, ...],
    test_size: float,
    random_state: int,
    n_blocks: int,
    val_size: float,
    results_dir: Path,
    preproc_opts: dict[str, Any],
    feat_opts: dict[str, Any],
    force_retrain: bool = False,
    allow_training: bool = True,
) -> pd.DataFrame:
    """Train (or reload) every fold x seed; return predictions with fold/condition/seed.

    With ``allow_training=False`` a fold without cached predictions raises
    :class:`~utils.cache.TrainingNotAllowedError` instead of training. A run that is only
    reloaded keeps its registry rows as they are.
    """
    check_training_flags(force_retrain=force_retrain, allow_training=allow_training)
    _, model_cls, model_label = resolve_dl_architecture(architecture, band)
    assert_window_identity(band=band, meta=meta, feature_df=feature_df)
    split_kwargs = {"test_size": test_size, "random_state": random_state, "n_blocks": n_blocks}
    folds = {}
    for held_out in generalization_folds(meta):
        folds[held_out] = split_generalization(meta, held_out_user=held_out, **split_kwargs)
        _assert_same_windows(feature_df, folds[held_out], held_out=held_out, **split_kwargs)

    targets = label_encoder.transform(meta["location"].astype(str))
    runs = []
    for seed in seeds:
        run_params = {**params, "model_label": model_label, "seed": int(seed)}
        config = {
            "preproc_opts": preproc_opts,
            "feat_opts": feat_opts,
            "model_params": run_params,
            "seed": int(seed),
            "split_params": {**split_kwargs, "validation_size": val_size, "train_split": "block"},
            "architecture_config": meta.attrs.get("room_representation_config"),
        }
        run_id = make_run_id(
            family="dl",
            model=model_label,
            band=band,
            split=SPLIT_NAME,
            normalization=str(preproc_opts.get("normalization", "none")),
            baseline_scope=preproc_opts.get("baseline_scope"),
            seed=int(seed),
            config=config,
        )
        write_run_manifest(run_id, config, results_root=results_dir)
        fold_results = [
            _fold_predictions(
                arrays,
                targets,
                train_df,
                test_df,
                fold=held_out,
                band=band,
                model_cls=model_cls,
                model_label=model_label,
                label_encoder=label_encoder,
                device=device,
                params=run_params,
                run_id=run_id,
                val_split={
                    "test_size": val_size,
                    "random_state": random_state + 1,
                    "n_blocks": n_blocks,
                },
                results_dir=results_dir,
                force_retrain=force_retrain,
                allow_training=allow_training,
            )
            for held_out, (train_df, test_df) in folds.items()
        ]
        predictions = pd.concat([fold for fold, _ in fold_results], ignore_index=True)
        trained = any(fold_trained for _, fold_trained in fold_results)
        if trained or not run_is_recorded(run_id, results_dir):
            record_run(
                run_id,
                predictions,
                params=run_params,
                preproc_opts=preproc_opts,
                feat_opts=feat_opts,
                n_train=sum(len(train_df) for train_df, _ in folds.values()),
                results_dir=results_dir,
                device=str(device),
            )
        runs.append(predictions)
    return pd.concat(runs, ignore_index=True)


def _assert_same_windows(
    feature_df: pd.DataFrame,
    fold: tuple[pd.DataFrame, pd.DataFrame],
    *,
    held_out: str,
    **split_kwargs: float,
) -> None:
    """Check that the CNN fold uses exactly the windows of the ML fold."""
    ml_train, ml_test = split_generalization(feature_df, held_out_user=held_out, **split_kwargs)
    train_df, test_df = fold
    same = _window_pairs(train_df).equals(_window_pairs(ml_train)) and _window_pairs(
        test_df
    ).equals(_window_pairs(ml_test))
    if not same or not test_df["condition"].equals(ml_test["condition"]):
        msg = f"SPLIT IDENTITY FAIL for fold {held_out}: CNN and ML windows differ."
        raise AssertionError(msg)


def _fold_predictions(  # noqa: PLR0913
    arrays: dict[str, np.ndarray],
    targets: np.ndarray,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    fold: str,
    band: str,
    model_cls: type[nn.Module],
    model_label: str,
    label_encoder: LabelEncoder,
    device: torch.device,
    params: dict[str, Any],
    run_id: str,
    val_split: dict[str, Any],
    results_dir: Path,
    force_retrain: bool,
    allow_training: bool,
) -> tuple[pd.DataFrame, bool]:
    """One CNN: early-stopped on a block split of ``train_df``, tested on every condition.

    Returns the predictions and whether the CNN was trained (False = reloaded).
    """
    # Seeding per fold keeps each fold reproducible whether or not others are cached.
    set_reproducible_seeds(int(params["seed"]))
    fit_df, val_df = split_dataframe(train_df, split_mode="block", **val_split)
    predictions, _, history = _train_predict_fold(
        band=band,
        arrays=arrays,
        targets=targets,
        label_encoder=label_encoder,
        device=device,
        params=params,
        model_label=model_label,
        model_cls=model_cls,
        split_mode=SPLIT_NAME,
        train_df=fit_df,
        protocol_train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        results_root=results_dir,
        run_id=run_id,
        fold=fold,
        force_retrain=force_retrain,
        allow_training=allow_training,
    )
    predictions = predictions.assign(
        condition=test_df["condition"].to_numpy(),
        fold=fold,
        train_split="block",
        seed=int(params["seed"]),
    )
    return predictions, not history.empty

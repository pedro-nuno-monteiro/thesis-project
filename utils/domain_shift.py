"""Cross-session fingerprint shift measures and their link to localization performance.

All measures are computed on the feature DataFrames from ``feature_pipeline`` without any
extra scaling. A *profile* is the mean of one feature family (default ``mean``) over all
windows of a recording, for one ESP, across its retained subcarriers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.config import ANCHOR_GROUPS
from utils.fingerprint import (
    FEATURE_COLUMN_PATTERN,
    fingerprint_feature_columns,
    fingerprints_by_trial,
    normalize_position,
    normalize_two_digit_id,
)
from utils.results import (
    location_distance_error,
    location_grid_coordinates,
    room_label_for_location,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

ESP_BANDS = {esp: band for band, esps in ANCHOR_GROUPS.items() for esp in esps}
SHIFT_METRICS = ("pearson_r", "rmse", "mean_offset", "scale_ratio", "smd", "shift_ratio")
SHIFT_METRIC_LABELS = {
    "pearson_r": "Pearson r (profile shape)",
    "rmse": "RMSE (magnitude-sensitive)",
    "mean_offset": "Mean offset (trial B - trial A)",
    "scale_ratio": "Scale ratio (SD B / SD A)",
    "smd": "Standardized mean difference",
    "shift_ratio": "Shift ratio (RMSE / neighbour RMSE)",
    "neighbour_rmse": "Neighbour RMSE (same session)",
    "within_sd": "Within-recording SD",
}
SHIFT_METRIC_REFERENCES = {
    "pearson_r": 0.0,
    "mean_offset": 0.0,
    "scale_ratio": 1.0,
    "smd": 1.0,
    "shift_ratio": 1.0,
}
SHIFT_METRIC_CMAPS = {"pearson_r": "viridis", "scale_ratio": "RdBu_r", "mean_offset": "RdBu_r"}
PERFORMANCE_METRICS = ("position_accuracy", "mean_distance_error", "room_accuracy")
PERFORMANCE_LABELS = {
    "position_accuracy": "Position accuracy",
    "mean_distance_error": "Mean distance error (grid cells)",
    "median_distance_error": "Median distance error (grid cells)",
    "room_accuracy": "Room accuracy",
    "position_accuracy_drop": "Accuracy drop (within - cross)",
    "distance_error_increase": "Error increase (cross - within, grid cells)",
}
PAIRED_TRIALS = {"within": "01", "cross": "02"}
EMBEDDING_METHODS = ("lda", "pca")
EMBEDDING_COLUMNS = ("dim1", "dim2")
_EPS = 1e-12


def _family_columns(
    df: pd.DataFrame,
    feature_family: str,
    exclude_subcarriers: dict[str, Sequence[int]] | None = None,
) -> dict[str, list[str]]:
    """Map each ESP to its ``feature_family`` columns, in subcarrier order.

    ``exclude_subcarriers`` maps an ESP to zero-based retained indices to leave out.
    """
    exclude = exclude_subcarriers or {}
    columns: dict[str, list[str]] = {}
    for column in df.columns:
        match = FEATURE_COLUMN_PATTERN.fullmatch(str(column))
        if match is None or match.group(2) != feature_family:
            continue
        esp, _, subcarrier = match.groups()
        if int(subcarrier) not in exclude.get(esp, ()):
            columns.setdefault(esp, []).append(column)
    return columns


def _normalized_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with canonical user/trial/location values."""
    return df.assign(
        user=df["user"].map(normalize_two_digit_id),
        trial=df["trial"].map(normalize_two_digit_id),
        location=df["location"].map(normalize_position),
    )


def recording_profiles(
    df: pd.DataFrame,
    *,
    feature_family: str = "mean",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Mean and SD across windows of every recording, plus its window count.

    The returned frames are indexed by (user, location, trial) and hold the
    ``feature_family`` columns of every ESP.
    """
    columns = [column for cols in _family_columns(df, feature_family).values() for column in cols]
    grouped = _normalized_metadata(df).groupby(["user", "location", "trial"])[columns]
    return grouped.mean(), grouped.std(ddof=1), grouped.size()


def within_recording_sd_table(df: pd.DataFrame, *, feature_family: str = "mean") -> pd.DataFrame:
    """Within-recording SD across windows, averaged over subcarriers, per recording and ESP."""
    _, sds, counts = recording_profiles(df, feature_family=feature_family)
    rows = []
    for esp, columns in _family_columns(df, feature_family).items():
        esp_sd = sds[columns].mean(axis=1, skipna=True)
        rows.append(
            pd.DataFrame(
                {"esp": esp, "band": ESP_BANDS[esp], "within_sd": esp_sd, "windows": counts}
            )
        )
    return pd.concat(rows).reset_index()


def grid_neighbours(locations: Sequence[str]) -> dict[str, list[str]]:
    """Map each location to its 4-connected grid neighbours in the same room."""
    coordinates = {location: location_grid_coordinates(location) for location in locations}
    rooms = {location: room_label_for_location(location) for location in locations}
    neighbours = {}
    for location, (row, column) in coordinates.items():
        neighbours[location] = [
            other
            for other, (other_row, other_column) in coordinates.items()
            if rooms[other] == rooms[location]
            and abs(other_row - row) + abs(other_column - column) == 1
        ]
    return neighbours


def _row_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of two equally shaped arrays (NaN-aware)."""
    a_centered = a - np.nanmean(a, axis=1, keepdims=True)
    b_centered = b - np.nanmean(b, axis=1, keepdims=True)
    numerator = np.nansum(a_centered * b_centered, axis=1)
    denominator = np.sqrt(np.nansum(a_centered**2, axis=1) * np.nansum(b_centered**2, axis=1))
    return numerator / np.maximum(denominator, _EPS)


def _row_rmse(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise root-mean-square difference (NaN-aware)."""
    return np.sqrt(np.nanmean((b - a) ** 2, axis=1))


def cross_session_similarity(
    df: pd.DataFrame,
    *,
    feature_family: str = "mean",
    trials: tuple[str, str] = ("01", "02"),
    exclude_subcarriers: dict[str, Sequence[int]] | None = None,
) -> pd.DataFrame:
    """Per (user, location, ESP) similarity between the trial-A and trial-B profiles.

    Only users recorded in both trials are included; ``exclude_subcarriers`` (ESP ->
    zero-based retained indices, e.g. pilot tones) drops subcarriers from every measure.
    Columns:

    - ``pearson_r``: correlation of the two subcarrier profiles (shape only);
    - ``rmse``: root-mean-square profile difference (magnitude-sensitive);
    - ``mean_offset``: mean of (B - A) over subcarriers (level change);
    - ``scale_ratio``: SD of B's profile over SD of A's profile (contrast change);
    - ``smd``: mean over subcarriers of ``|B - A|`` divided by the pooled within-recording
      SD across windows (shift relative to window-to-window variability);
    - ``neighbour_rmse``: mean RMSE between A's profile and the trial-A profiles of the
      same user at the 4-connected neighbouring positions in the same room;
    - ``shift_ratio``: ``rmse / neighbour_rmse`` (above 1, the session shift is larger
      than the difference between adjacent reference points).
    """
    trial_a, trial_b = (normalize_two_digit_id(trial) for trial in trials)
    means, sds, counts = recording_profiles(df, feature_family=feature_family)
    means_a = means.xs(trial_a, level="trial")
    means_b = means.xs(trial_b, level="trial")
    pairs = means_a.index.intersection(means_b.index)
    neighbours = grid_neighbours(sorted(means_a.index.get_level_values("location").unique()))

    tables = []
    for esp, columns in _family_columns(df, feature_family, exclude_subcarriers).items():
        a = means_a.loc[pairs, columns].to_numpy(dtype=float)
        b = means_b.loc[pairs, columns].to_numpy(dtype=float)
        sd_a = sds.xs(trial_a, level="trial").loc[pairs, columns].to_numpy(dtype=float)
        sd_b = sds.xs(trial_b, level="trial").loc[pairs, columns].to_numpy(dtype=float)
        pooled_sd = np.sqrt((sd_a**2 + sd_b**2) / 2)

        reference = means_a[columns]
        neighbour_rmse = []
        for (user, location), profile in zip(pairs, a, strict=True):
            keys = [(user, other) for other in neighbours.get(location, [])]
            keys = [key for key in keys if key in reference.index]
            if not keys:
                neighbour_rmse.append(np.nan)
                continue
            others = reference.loc[keys].to_numpy(dtype=float)
            neighbour_rmse.append(
                float(np.mean(_row_rmse(np.tile(profile, (len(keys), 1)), others)))
            )

        rmse = _row_rmse(a, b)
        table = pd.DataFrame(
            {
                "user": pairs.get_level_values("user"),
                "location": pairs.get_level_values("location"),
                "esp": esp,
                "band": ESP_BANDS[esp],
                "windows_a": counts.xs(trial_a, level="trial").loc[pairs].to_numpy(),
                "windows_b": counts.xs(trial_b, level="trial").loc[pairs].to_numpy(),
                "pearson_r": _row_pearson(a, b),
                "rmse": rmse,
                "mean_offset": np.nanmean(b - a, axis=1),
                "scale_ratio": np.nanstd(b, axis=1) / np.maximum(np.nanstd(a, axis=1), _EPS),
                "smd": np.nanmean(np.abs(b - a) / np.maximum(pooled_sd, _EPS), axis=1),
                "neighbour_rmse": neighbour_rmse,
            }
        )
        table["shift_ratio"] = table["rmse"] / table["neighbour_rmse"]
        tables.append(table)
    result = pd.concat(tables, ignore_index=True)
    result.insert(2, "room", result["location"].map(room_label_for_location))
    return result


def shift_summary_by_esp(
    similarity: pd.DataFrame,
    *,
    by: Sequence[str] = ("esp",),
    metrics: Sequence[str] = SHIFT_METRICS,
) -> pd.DataFrame:
    """Median of every shift metric per ESP (or another grouping)."""
    keys = list(by)
    if "band" not in keys and "esp" in keys:
        keys = [*keys, "band"]
    summary = similarity.groupby(keys)[list(metrics)].median()
    summary.insert(0, "pairs", similarity.groupby(keys).size())
    return summary.reset_index()


def location_shift_table(
    similarity: pd.DataFrame,
    *,
    metrics: Sequence[str] = SHIFT_METRICS,
    esps: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Median of every shift metric across ESPs, per (user, location)."""
    frame = similarity if esps is None else similarity.loc[similarity["esp"].isin(esps)]
    return frame.groupby(["user", "location", "room"])[list(metrics)].median().reset_index()


def localization_by_location(predictions: pd.DataFrame) -> pd.DataFrame:
    """Position/room accuracy and distance errors per (user, true location)."""
    frame = predictions.assign(
        user=predictions["user"].map(normalize_two_digit_id),
        location=predictions["true_location"].map(normalize_position),
        correct=predictions["true_location"] == predictions["pred_location"],
        room_correct=predictions["true_room"] == predictions["pred_room"],
    )
    return (
        frame.groupby(["user", "location"])
        .agg(
            windows=("correct", "size"),
            position_accuracy=("correct", "mean"),
            room_accuracy=("room_correct", "mean"),
            mean_distance_error=("distance_error", "mean"),
            median_distance_error=("distance_error", "median"),
        )
        .reset_index()
    )


def paired_localization_by_location(predictions: pd.DataFrame) -> pd.DataFrame:
    """Cross-session localization per (user, location), next to its within-session drop.

    ``predictions`` come from a ``paired`` run: one model tested on held-out Trial-01
    blocks (within) and on Trial 02 (cross). The unprefixed columns are the cross-session
    ones, as in ``localization_by_location``; ``within_*`` columns hold the within-session
    values of the same model, and ``position_accuracy_drop`` / ``distance_error_increase``
    the change from within to cross, which removes how hard each position is anyway.
    """
    trials = predictions["trial"].map(normalize_two_digit_id)
    cross = localization_by_location(predictions.loc[trials == PAIRED_TRIALS["cross"]])
    within = localization_by_location(predictions.loc[trials == PAIRED_TRIALS["within"]])
    within = within.rename(
        columns={
            name: f"within_{name}" for name in within.columns if name not in {"user", "location"}
        }
    )
    merged = cross.merge(within, on=["user", "location"], how="left")
    merged["position_accuracy_drop"] = (
        merged["within_position_accuracy"] - merged["position_accuracy"]
    )
    merged["distance_error_increase"] = (
        merged["mean_distance_error"] - merged["within_mean_distance_error"]
    )
    return merged


def shift_localization_table(
    location_shift: pd.DataFrame,
    localization: pd.DataFrame,
) -> pd.DataFrame:
    """Join position/volunteer-level shift measures with localization performance."""
    return location_shift.merge(localization, on=["user", "location"], how="inner")


def _spearman_row(x: pd.Series, y: pd.Series) -> dict[str, float]:
    valid = x.notna() & y.notna()
    if valid.sum() < 3:  # noqa: PLR2004
        return {"spearman_rho": np.nan, "p_value": np.nan, "n": int(valid.sum())}
    result = spearmanr(x[valid], y[valid])
    return {
        "spearman_rho": float(result.statistic),
        "p_value": float(result.pvalue),
        "n": int(valid.sum()),
    }


def shift_localization_correlations(
    merged: pd.DataFrame,
    *,
    shift_metrics: Sequence[str] = SHIFT_METRICS,
    performance_metrics: Sequence[str] = PERFORMANCE_METRICS,
) -> pd.DataFrame:
    """Spearman correlations between shift and performance, pooled and per user."""
    groups = [("all", merged), *merged.groupby("user")]
    rows = [
        {
            "user": user,
            "shift_metric": shift_metric,
            "performance_metric": performance_metric,
            **_spearman_row(frame[shift_metric], frame[performance_metric]),
        }
        for user, frame in groups
        for shift_metric in shift_metrics
        for performance_metric in performance_metrics
    ]
    return pd.DataFrame(rows)


def esp_shift_localization_correlations(
    similarity: pd.DataFrame,
    localization: pd.DataFrame,
    *,
    shift_metric: str = "rmse",
    performance_metric: str = "mean_distance_error",
) -> pd.DataFrame:
    """Spearman correlation per ESP between its shift metric and location-level performance."""
    merged = similarity.merge(localization, on=["user", "location"], how="inner")
    rows = [
        {
            "esp": esp,
            "band": frame["band"].iloc[0],
            "shift_metric": shift_metric,
            "performance_metric": performance_metric,
            **_spearman_row(frame[shift_metric], frame[performance_metric]),
        }
        for esp, frame in merged.groupby("esp")
    ]
    return pd.DataFrame(rows)


def filter_users(df: pd.DataFrame, users: Sequence[str]) -> pd.DataFrame:
    """Rows of ``df`` whose user is in ``users`` (any id format, e.g. ``3`` or ``"03"``)."""
    wanted = {normalize_two_digit_id(user) for user in users}
    return df.loc[df["user"].map(normalize_two_digit_id).isin(wanted)].copy()


def profiles_by_user_trial(
    df: pd.DataFrame,
    *,
    position: str,
    users: Sequence[str],
    trials: Sequence[str] = ("01", "02"),
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Organized mean and SD fingerprints of one position for every (user, trial).

    Keys are ``"User XX / TYY"``, ready for ``plot_fingerprint_facets``. Pairs without
    recordings are left out.
    """
    means: dict[str, pd.DataFrame] = {}
    sds: dict[str, pd.DataFrame] = {}
    for user in users:
        user_id = normalize_two_digit_id(user)
        result = fingerprints_by_trial(df, position=position, user=user_id, trials=trials)
        for (label, mean), sd in zip(result.means.items(), result.sds.values(), strict=True):
            trial_id = label.split()[1]
            key = f"User {user_id} / T{trial_id}"
            means[key] = mean
            sds[key] = sd
    return means, sds


def profiles_by_position(
    df: pd.DataFrame,
    *,
    positions: Sequence[str],
    user: str,
    trial: str = "01",
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Organized mean and SD fingerprints of several positions of one user and trial.

    Keys are the position labels; positions without recordings are left out.
    """
    means: dict[str, pd.DataFrame] = {}
    sds: dict[str, pd.DataFrame] = {}
    for position in positions:
        result = fingerprints_by_trial(df, position=position, user=user, trials=(trial,))
        if result.means:
            means[normalize_position(position)] = next(iter(result.means.values()))
            sds[normalize_position(position)] = next(iter(result.sds.values()))
    return means, sds


def fit_fingerprint_embedding(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    fit_mask: pd.Series,
    method: str = "lda",
    pca_components: int = 50,
    n_components: int | None = 2,
    columns: Sequence[str] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Fit a projection of the fingerprint on the ``fit_mask`` rows only.

    Every feature column is mean-imputed and standardized with statistics of the fit rows.
    ``"pca"`` keeps the leading principal components. ``"lda"`` first reduces to
    ``pca_components`` principal components (regularizes LDA, which would otherwise
    separate the fit windows almost perfectly in thousands of dimensions) and then keeps
    the discriminants that best separate the fit rows' locations.

    ``n_components`` is the output dimension (2 for plots; ``None`` keeps every
    discriminant, or ``pca_components`` for PCA). ``columns`` restricts the input to a
    subset of feature columns (default: all of them, i.e. every ESP and family).
    """
    method = str(method).lower()
    if method not in EMBEDDING_METHODS:
        msg = f"method must be one of {EMBEDDING_METHODS}, got {method!r}."
        raise ValueError(msg)
    columns = list(columns) if columns is not None else fingerprint_feature_columns(df)
    fit_rows = df.loc[fit_mask.reindex(df.index, fill_value=False).astype(bool)]
    if fit_rows.empty:
        msg = "fit_mask selects no rows."
        raise ValueError(msg)
    x = fit_rows[columns].to_numpy(dtype=float)
    steps: list[tuple[str, object]] = [
        ("impute", SimpleImputer(strategy="mean", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ]
    if method == "pca":
        n_pca = min(n_components or pca_components, len(fit_rows), len(columns))
        steps.append(("pca", PCA(n_components=n_pca, random_state=random_state)))
        embedding = Pipeline(steps).fit(x)
    else:
        n_classes = fit_rows["location"].nunique()
        n_pca = max(2, min(pca_components, len(fit_rows) - n_classes, len(columns)))
        steps.append(("pca", PCA(n_components=n_pca, random_state=random_state)))
        steps.append(("lda", LinearDiscriminantAnalysis(n_components=n_components)))
        embedding = Pipeline(steps).fit(x, fit_rows["location"].map(normalize_position))
    embedding.feature_columns_ = columns
    return embedding


def embed_windows(df: pd.DataFrame, embedding: Pipeline) -> pd.DataFrame:
    """Project every window of ``df`` with a fitted embedding.

    Returns user, trial, location, room and ``dim1``/``dim2``.
    """
    x = df.reindex(columns=embedding.feature_columns_).to_numpy(dtype=float)
    projected = embedding.transform(x)
    meta = _normalized_metadata(df)[["user", "trial", "location"]].reset_index(drop=True)
    meta["room"] = meta["location"].map(room_label_for_location)
    meta[list(EMBEDDING_COLUMNS)] = projected[:, :2]
    return meta


def centroid_table(
    embedded: pd.DataFrame,
    *,
    by: Sequence[str] = ("user", "trial", "location"),
) -> pd.DataFrame:
    """Centroid, 2x2 covariance (``var1``, ``var2``, ``cov12``) and size of every group."""
    grouped = embedded.groupby(list(by))
    table = grouped[list(EMBEDDING_COLUMNS)].mean()
    table["var1"] = grouped["dim1"].var(ddof=1)
    table["var2"] = grouped["dim2"].var(ddof=1)
    table["cov12"] = grouped[list(EMBEDDING_COLUMNS)].apply(
        lambda group: group["dim1"].cov(group["dim2"])
    )
    table["windows"] = grouped.size()
    return table.reset_index()


def centroid_shift_table(
    centroids: pd.DataFrame,
    *,
    trials: tuple[str, str] = ("01", "02"),
) -> pd.DataFrame:
    """How far each (user, location) centroid moves between trials, in embedding units.

    - ``shift``: distance between the trial-A and trial-B centroids;
    - ``nearest_other``: distance from the trial-A centroid to the closest trial-A centroid
      of another location of the same user;
    - ``embedding_shift_ratio``: ``shift / nearest_other`` (above 1, the session moves the
      fingerprint further than the gap to the closest other position);
    - ``nearest_a_location``: the trial-A location whose centroid is closest to the
      trial-B centroid, and ``nearest_is_correct`` whether that is the true location.

    Ratios are dimensionless, so they can be compared across normalizations.
    """
    trial_a, trial_b = (normalize_two_digit_id(trial) for trial in trials)
    rows = []
    for user, group in centroids.groupby("user"):
        a = group.loc[group["trial"] == trial_a].set_index("location")[list(EMBEDDING_COLUMNS)]
        b = group.loc[group["trial"] == trial_b].set_index("location")[list(EMBEDDING_COLUMNS)]
        a_points = a.to_numpy(dtype=float)
        for location in a.index.intersection(b.index):
            point_a = a.loc[location].to_numpy(dtype=float)
            point_b = b.loc[location].to_numpy(dtype=float)
            to_a = np.linalg.norm(a_points - point_a, axis=1)
            to_b = np.linalg.norm(a_points - point_b, axis=1)
            others = a.index != location
            shift = float(np.linalg.norm(point_b - point_a))
            nearest_other = float(to_a[others].min()) if others.any() else np.nan
            nearest = str(a.index[int(np.argmin(to_b))])
            rows.append(
                {
                    "user": user,
                    "location": location,
                    "room": room_label_for_location(location),
                    "shift": shift,
                    "nearest_other": nearest_other,
                    "embedding_shift_ratio": shift / max(nearest_other, _EPS),
                    "nearest_a_location": nearest,
                    "nearest_is_correct": nearest == location,
                }
            )
    return pd.DataFrame(rows)


def compare_normalizations(
    similarities: dict[str, pd.DataFrame],
    centroid_shifts: dict[str, pd.DataFrame] | None = None,
    *,
    by: Sequence[str] = ("user",),
) -> pd.DataFrame:
    """Per-group medians of the scale-free shift metrics for several normalizations.

    ``similarities`` maps a normalization label to a ``cross_session_similarity`` table;
    ``centroid_shifts`` (same labels) adds the embedding ratio and the share of positions
    whose trial-B centroid lands nearest its own trial-A centroid.
    """
    keys = list(by)
    frames = []
    for label, similarity in similarities.items():
        location = location_shift_table(similarity, metrics=("pearson_r", "shift_ratio"))
        summary = location.groupby(keys)[["pearson_r", "shift_ratio"]].median()
        summary["shift_ratio_above_1"] = location.groupby(keys)["shift_ratio"].apply(
            lambda values: float((values > 1).mean())
        )
        if centroid_shifts is not None and label in centroid_shifts:
            shifts = centroid_shifts[label].groupby(keys)
            summary["embedding_shift_ratio"] = shifts["embedding_shift_ratio"].median()
            summary["nearest_centroid_correct"] = shifts["nearest_is_correct"].mean()
        summary.insert(0, "normalization", label)
        frames.append(summary.reset_index())
    return pd.concat(frames, ignore_index=True)


def neighbour_centroids(
    embedded: pd.DataFrame,
    *,
    position: str,
    trial: str = "01",
) -> pd.DataFrame:
    """Centroids (pooled over users) of ``position``'s grid neighbours in ``trial``.

    Used as the "one grid cell" scale reference in a cross-session bubble map.
    """
    location = normalize_position(position)
    neighbours = grid_neighbours(sorted(embedded["location"].unique())).get(location, [])
    mask = embedded["location"].isin(neighbours) & embedded["trial"].eq(
        normalize_two_digit_id(trial)
    )
    return centroid_table(embedded.loc[mask], by=("location",))


def ideal_reference_features(
    df: pd.DataFrame,
    *,
    template_trial: str = "01",
    noise_scale: float = 0.25,
    random_state: int = 42,
) -> pd.DataFrame:
    """Synthetic "ideal system" counterpart of ``df``, for reference plots.

    In the ideal system a fingerprint depends on the position only: every window of every
    (user, trial) at a position is the position template plus small noise. That means no
    session shift, no volunteer effect, and positions separated by the real gap between
    their templates.

    - template: mean of the ``template_trial`` windows at each location, pooled over the
      users in ``df``;
    - noise: Gaussian with ``noise_scale`` x the median within-recording SD of each feature
      column (the real window-to-window spread, shrunk).

    The rows, metadata and window counts are the same as in ``df``, so every analysis and
    plot runs on it unchanged. The feature families are perturbed independently (e.g.
    ``variance`` is not kept equal to ``std**2``); the values are a visual reference, not
    a physical simulation.
    """
    columns = fingerprint_feature_columns(df)
    meta = _normalized_metadata(df)
    template_rows = meta.loc[meta["trial"].eq(normalize_two_digit_id(template_trial))]
    if template_rows.empty:
        msg = f"No rows in template trial {template_trial!r}."
        raise ValueError(msg)
    templates = template_rows.groupby("location")[columns].mean()
    noise_sd = template_rows.groupby(["user", "location"])[columns].std(ddof=1).median().fillna(0.0)
    missing = sorted(set(meta["location"]) - set(templates.index))
    if missing:
        msg = f"Locations without a template-trial recording: {missing}."
        raise ValueError(msg)

    rng = np.random.default_rng(random_state)
    values = templates.loc[meta["location"]].to_numpy(dtype=float, copy=True)
    values += rng.normal(size=values.shape) * (noise_scale * noise_sd.to_numpy(dtype=float))
    ideal = df.copy()
    ideal[columns] = values
    return ideal


def ideal_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Perfect-classifier counterpart of a predictions table (every window correct)."""
    ideal = predictions.copy()
    for target, source in (
        ("pred_position", "true_position"),
        ("pred_location", "true_location"),
        ("pred_room", "true_room"),
        ("pred_x", "true_x"),
        ("pred_y", "true_y"),
    ):
        if target in ideal.columns and source in ideal.columns:
            ideal[target] = ideal[source]
    ideal["distance_error"] = 0.0
    return ideal


def build_fingerprint_space(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    trials: tuple[str, str] = ("01", "02"),
    method: str = "lda",
    pca_components: int = 50,
    feature_family: str = "mean",
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Embedding (fit on ``trials[0]``), centroids, centroid shifts and similarity of ``df``.

    Returns ``windows``, ``centroids``, ``shifts`` (``centroid_shift_table``) and
    ``similarity`` (``cross_session_similarity``), so measured and ideal-reference data
    go through exactly the same steps.
    """
    fit_mask = df["trial"].map(normalize_two_digit_id).eq(normalize_two_digit_id(trials[0]))
    embedding = fit_fingerprint_embedding(
        df,
        fit_mask=fit_mask,
        method=method,
        pca_components=pca_components,
        random_state=random_state,
    )
    windows = embed_windows(df, embedding)
    centroids = centroid_table(windows)
    return {
        "windows": windows,
        "centroids": centroids,
        "shifts": centroid_shift_table(centroids, trials=trials),
        "similarity": cross_session_similarity(df, feature_family=feature_family, trials=trials),
    }


# ---------------------------------------------------------------------------
# Position-centred analysis (Fingerprint_Analysis.ipynb)
# ---------------------------------------------------------------------------

TEST_SETS = tuple(PAIRED_TRIALS)
CASE_GROUPS = ("stable", "typical", "unstable")
DISTANCE_UNIT = "grid cells"
POSITION_SCORE_LABELS = {
    "f1": "F1 score",
    "recall": "Recall (share of the position's windows found)",
    "precision": "Precision (share of the predictions that are right)",
    "home_score": "Home score (share nearest to own position)",
    "displacement_ratio": "Displacement ratio (in position gaps)",
    "mean_error": f"Mean distance error ({DISTANCE_UNIT})",
}


def _test_set_of_trial(trials: pd.Series) -> pd.Series:
    """Map trial ids to the paired test-set names (``01`` -> within, ``02`` -> cross)."""
    names = {trial: name for name, trial in PAIRED_TRIALS.items()}
    return trials.map(normalize_two_digit_id).map(names)


def _prediction_frame(predictions: pd.DataFrame, users: Sequence[str] | None) -> pd.DataFrame:
    """Canonical user/location/test-set columns of a paired predictions table."""
    frame = predictions.assign(
        user=predictions["user"].map(normalize_two_digit_id),
        true_location=predictions["true_location"].map(normalize_position),
        pred_location=predictions["pred_location"].map(normalize_position),
        test_set=_test_set_of_trial(predictions["trial"]),
    )
    if users is not None:
        frame = frame.loc[frame["user"].isin({normalize_two_digit_id(user) for user in users})]
    return frame.assign(
        correct=frame["true_location"].eq(frame["pred_location"]),
        room_correct=frame["true_location"]
        .map(room_label_for_location)
        .eq(frame["pred_location"].map(room_label_for_location)),
    )


def _position_rows(group: pd.DataFrame) -> pd.DataFrame:
    """Per true location: recall, precision, F1, errors and prediction shares of one group."""
    total = len(group)
    by_true = group.groupby("true_location")
    pred_counts = group["pred_location"].value_counts()
    table = by_true.agg(
        windows=("correct", "size"),
        hits=("correct", "sum"),
        mean_error=("distance_error", "mean"),
        median_error=("distance_error", "median"),
    )
    table["recall"] = table["hits"] / table["windows"]
    predicted = pred_counts.reindex(table.index).fillna(0)
    table["precision"] = (table["hits"] / predicted.where(predicted > 0)).astype(float)
    precision = table["precision"].fillna(0.0)
    denominator = precision + table["recall"]
    table["f1"] = (2 * precision * table["recall"] / denominator.where(denominator > 0)).fillna(0.0)
    table["room_accuracy"] = by_true["room_correct"].mean()
    table["true_share"] = table["windows"] / total
    table["pred_share"] = predicted / total
    table["inflation"] = table["pred_share"] / table["true_share"]
    majority = by_true["pred_location"].agg(lambda values: values.value_counts().index[0])
    table["majority_location"] = majority
    table["majority_share"] = by_true["pred_location"].agg(
        lambda values: values.value_counts(normalize=True).iloc[0]
    )
    return table.drop(columns="hits").rename_axis("location").reset_index()


def position_scores(
    predictions: pd.DataFrame,
    *,
    users: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Per-position localization scores on each paired test set, pooled and per volunteer.

    ``predictions`` is a ``paired`` predictions table (RF, or the nearest-centroid table
    from ``fingerprint_stability``). One row per (test_set, user, location), with
    ``user == "all"`` pooling the selected ``users``:

    - ``recall``: share of the position's windows predicted as that position (the
      per-position "accuracy");
    - ``precision``: share of the windows *predicted* as the position that are really
      there. A position that absorbs other positions' windows (``inflation`` > 1,
      i.e. predicted more often than it occurs) has high recall but low precision;
    - ``f1``: harmonic mean of the two, the ranking score;
    - ``mean_error`` / ``median_error``: distance error in grid cells;
    - ``majority_location``: the most frequent prediction for the position's windows;
    - ``volunteers_ok`` / ``volunteers``: for how many volunteers that majority vote is
      the right position.
    """
    frame = _prediction_frame(predictions, users)
    tables = []
    for test_set, test_frame in frame.groupby("test_set"):
        for user, group in [("all", test_frame), *test_frame.groupby("user")]:
            tables.append(_position_rows(group).assign(test_set=test_set, user=user))
    table = pd.concat(tables, ignore_index=True)
    per_user = table.loc[table["user"] != "all"]
    agreement = (
        per_user.assign(ok=per_user["majority_location"].eq(per_user["location"]))
        .groupby(["test_set", "location"])["ok"]
        .agg(volunteers_ok="sum", volunteers="size")
        .reset_index()
    )
    table = table.merge(agreement, on=["test_set", "location"], how="left")
    table.insert(3, "room", table["location"].map(room_label_for_location))
    first = ["test_set", "user", "location", "room"]
    return table[first + [column for column in table.columns if column not in first]]


def prediction_flow(
    predictions: pd.DataFrame,
    *,
    test_set: str = "cross",
    users: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Where each position's windows go: one row per (true, predicted) location.

    ``share`` is the fraction of the true position's windows (pooled over ``users``)
    that land on ``pred_location``; ``distance`` is the grid distance between the two.
    """
    frame = _prediction_frame(predictions, users)
    frame = frame.loc[frame["test_set"] == test_set]
    flow = frame.groupby(["true_location", "pred_location"]).size().rename("windows").reset_index()
    flow["share"] = flow["windows"] / flow.groupby("true_location")["windows"].transform("sum")
    flow["distance"] = [
        location_distance_error(true, pred)
        for true, pred in zip(flow["true_location"], flow["pred_location"], strict=True)
    ]
    rooms = flow["true_location"].map(room_label_for_location)
    flow["same_room"] = rooms.eq(flow["pred_location"].map(room_label_for_location))
    flow["correct"] = flow["true_location"].eq(flow["pred_location"])
    return flow.sort_values(["true_location", "share"], ascending=[True, False]).reset_index(
        drop=True
    )


def top_destinations(flow: pd.DataFrame) -> pd.DataFrame:
    """Return the most frequent destination of every position (itself if mostly found)."""
    return flow.groupby("true_location", sort=False).head(1).reset_index(drop=True)


def chance_distance_errors(locations: Sequence[str]) -> np.ndarray:
    """Distance errors of a uniform random guess among ``locations`` (all true/guess pairs)."""
    labels = sorted({normalize_position(location) for location in locations})
    return np.array([location_distance_error(true, guess) for true in labels for guess in labels])


def select_case_positions(
    scores: pd.DataFrame,
    *,
    n: int = 6,
    metric: str = "f1",
    test_set: str = "cross",
    candidate_fraction: float = 0.25,
) -> pd.DataFrame:
    """Pick ``n`` case-study positions: equal numbers of stable, typical and unstable.

    Positions are ranked by the pooled (``user == "all"``) ``metric`` on ``test_set``,
    ties broken by the smaller mean error. *Stable* candidates come from the top,
    *typical* from around the median rank and *unstable* from the bottom (ties broken by
    the larger mean error); each group only looks at its first ``candidate_fraction`` of
    positions. Within that, a position from a room not yet covered is preferred, so the
    cases span the rooms when the candidates allow it. Deterministic.
    """
    if n % len(CASE_GROUPS):
        msg = f"n must be a multiple of {len(CASE_GROUPS)}, got {n}."
        raise ValueError(msg)
    table = scores.loc[scores["test_set"].eq(test_set) & scores["user"].eq("all")]
    ranked = table.sort_values(
        [metric, "mean_error", "location"], ascending=[False, True, True]
    ).reset_index(drop=True)
    ranked["rank"] = np.arange(1, len(ranked) + 1)
    middle = (len(ranked) + 1) / 2
    orderings = {
        "stable": ranked,
        "typical": ranked.assign(gap=(ranked["rank"] - middle).abs()).sort_values(["gap", "rank"]),
        "unstable": ranked.sort_values(
            [metric, "mean_error", "location"], ascending=[True, False, True]
        ),
    }
    per_group = n // len(CASE_GROUPS)
    window = max(per_group, int(np.ceil(len(ranked) * candidate_fraction)))
    chosen: list[dict[str, object]] = []
    for group in CASE_GROUPS:
        candidates = orderings[group].head(window)
        for _ in range(per_group):
            taken = {row["location"] for row in chosen}
            covered = {row["room"] for row in chosen}
            pool = candidates.loc[~candidates["location"].isin(taken)]
            fresh = pool.loc[~pool["room"].isin(covered)]
            pick = (fresh if not fresh.empty else pool).iloc[0]
            chosen.append({"group": group, **pick.to_dict()})
    columns = ["group", "location", "room", "rank", metric, "recall", "precision", "mean_error"]
    columns += [column for column in ("volunteers_ok", "volunteers") if column in ranked]
    return pd.DataFrame(chosen)[list(dict.fromkeys(columns))]


def esp_feature_columns(df: pd.DataFrame, esps: Sequence[str]) -> list[str]:
    """Feature columns (every family) of the given ESPs."""
    wanted = set(esps)
    return [
        column
        for column in fingerprint_feature_columns(df)
        if (match := FEATURE_COLUMN_PATTERN.fullmatch(str(column))) and match.group(1) in wanted
    ]


def fingerprint_stability(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    train_mask: pd.Series,
    test_masks: dict[str, pd.Series],
    users: Sequence[str] | None = None,
    columns: Sequence[str] | None = None,
    pca_components: int = 100,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """Model-free position stability in the space that separates the training positions.

    A PCA -> LDA space (every discriminant, not just two) is fit on the ``train_mask``
    rows, i.e. the paired split's training blocks, so the space is the one in which
    positions are separable for a model trained on those blocks. Each position's
    *training centroid* pools all training users. For every test window, the nearest
    training centroid is its nearest-centroid prediction.

    Returns a dict with:

    - ``predictions``: a paired-style predictions table (``true_location``,
      ``pred_location``, ``distance_error``, ``trial``, ``user``), usable with
      ``position_scores`` and ``prediction_flow``;
    - ``positions``: per (test_set, user, location), with ``user == "all"`` pooling the
      volunteers: ``home_score`` (share of windows whose nearest pooled training
      centroid is their own position: the model's view), ``displacement`` (the
      volunteer's test centroid to the *same volunteer's* training centroid of the
      position) and ``displacement_ratio`` (displacement / distance from that training
      centroid to the volunteer's nearest other position). Below 1, the fingerprint moved
      less than the gap to the closest other position; "all" rows average volunteers;
    - ``coords``: metadata and LDA coordinates of every train and test window (``set``).
    """
    from scipy.spatial.distance import cdist  # noqa: PLC0415

    train_mask = train_mask.reindex(df.index, fill_value=False).astype(bool)
    embedding = fit_fingerprint_embedding(
        df,
        fit_mask=train_mask,
        method="lda",
        pca_components=pca_components,
        n_components=None,
        columns=columns,
        random_state=random_state,
    )
    meta = _normalized_metadata(df)
    user_ok = (
        meta["user"].isin({normalize_two_digit_id(user) for user in users})
        if users is not None
        else pd.Series(data=True, index=df.index)
    )

    def project(mask: pd.Series, set_name: str) -> pd.DataFrame:
        rows = df.loc[mask]
        values = embedding.transform(
            rows.reindex(columns=embedding.feature_columns_).to_numpy(dtype=float)
        )
        dims = [f"dim{index + 1}" for index in range(values.shape[1])]
        frame = meta.loc[mask, ["user", "trial", "location"]].assign(set=set_name)
        if "window_idx" in rows:
            frame["window_idx"] = rows["window_idx"].to_numpy()
        return pd.concat([frame, pd.DataFrame(values, index=rows.index, columns=dims)], axis=1)

    train = project(train_mask, "train")
    dims = [column for column in train.columns if column.startswith("dim")]
    centroids = train.groupby("location")[dims].mean()
    labels = centroids.index.to_numpy()
    centre = centroids.to_numpy()
    # Session displacement is measured per volunteer: from the volunteer's own training
    # centroid, relative to the gap to that volunteer's nearest other position.
    user_centroids = train.groupby(["user", "location"])[dims].mean()
    user_nearest_other = []
    for _, group in user_centroids.groupby(level="user"):
        gaps = cdist(group.to_numpy(), group.to_numpy())
        np.fill_diagonal(gaps, np.inf)
        user_nearest_other.append(pd.Series(gaps.min(axis=1), index=group.index))
    user_nearest_other = pd.concat(user_nearest_other)

    coords, predictions, rows = [train], [], []
    for test_set, mask in test_masks.items():
        test = project(mask.reindex(df.index, fill_value=False).astype(bool) & user_ok, test_set)
        coords.append(test)
        predicted = labels[cdist(test[dims].to_numpy(), centre).argmin(axis=1)]
        predictions.append(
            pd.DataFrame(
                {
                    "user": test["user"].to_numpy(),
                    "trial": test["trial"].to_numpy(),
                    "true_location": test["location"].to_numpy(),
                    "pred_location": predicted,
                }
            )
        )
        test = test.assign(home=predicted == test["location"].to_numpy())
        grouped = test.groupby(["user", "location"])
        user_rows = grouped[dims].mean()
        keys = user_rows.index.intersection(user_centroids.index)
        displacement = pd.Series(
            np.linalg.norm(
                user_rows.loc[keys].to_numpy() - user_centroids.loc[keys].to_numpy(), axis=1
            ),
            index=keys,
        )
        per_user = pd.DataFrame(
            {
                "windows": grouped.size(),
                "home_score": grouped["home"].mean(),
                "displacement": displacement,
                "nearest_other": user_nearest_other,
            }
        ).dropna(subset=["windows"])
        per_user.index = per_user.index.set_names(["user", "location"])
        per_user = per_user.reset_index()
        per_user["displacement_ratio"] = per_user["displacement"] / per_user["nearest_other"]
        pooled = per_user.groupby("location").agg(
            windows=("windows", "sum"),
            displacement=("displacement", "mean"),
            nearest_other=("nearest_other", "first"),
            displacement_ratio=("displacement_ratio", "mean"),
        )
        pooled["home_score"] = test.groupby("location")["home"].mean()
        rows.append(pd.concat([per_user, pooled.reset_index().assign(user="all")]))
        rows[-1]["test_set"] = test_set

    predictions_table = pd.concat(predictions, ignore_index=True)
    predictions_table["distance_error"] = [
        location_distance_error(true, pred)
        for true, pred in zip(
            predictions_table["true_location"], predictions_table["pred_location"], strict=True
        )
    ]
    positions = pd.concat(rows, ignore_index=True)
    positions.insert(2, "room", positions["location"].map(room_label_for_location))
    first = ["test_set", "user", "location", "room"]
    positions = positions[first + [column for column in positions if column not in first]]
    return {
        "predictions": predictions_table,
        "positions": positions,
        "coords": pd.concat(coords, ignore_index=True),
    }


def stability_summary(positions: pd.DataFrame) -> pd.DataFrame:
    """Pooled (``user == "all"``) summary of a ``fingerprint_stability`` positions table."""
    pooled = positions.loc[positions["user"].eq("all")]
    return (
        pooled.groupby("test_set")
        .agg(
            positions=("location", "size"),
            home_score_mean=("home_score", "mean"),
            home_score_median=("home_score", "median"),
            displacement_ratio_median=("displacement_ratio", "median"),
            ratio_above_1=("displacement_ratio", lambda values: float((values > 1).mean())),
        )
        .reindex([name for name in TEST_SETS if name in set(pooled["test_set"])])
        .reset_index()
    )


def anchor_variants(
    room_anchor_pairs: dict[str, list[tuple[str, str]]],
    *,
    anchor_groups: dict[str, list[str]] = ANCHOR_GROUPS,
) -> dict[str, list[str]]:
    """ESP subsets for the anchor ablation: all, each pair left out, each band alone."""
    every = [esp for esps in anchor_groups.values() for esp in esps]
    variants = {"All ESPs": every}
    for pairs in room_anchor_pairs.values():
        for pair in pairs:
            label = "without " + "+".join(esp.removeprefix("esp_") for esp in pair)
            variants[label] = [esp for esp in every if esp not in pair]
    for band, esps in anchor_groups.items():
        variants[f"{band} only"] = list(esps)
    return variants


def anchor_ablation_stability(  # noqa: PLR0913
    df: pd.DataFrame,
    *,
    train_mask: pd.Series,
    test_masks: dict[str, pd.Series],
    variants: dict[str, Sequence[str]],
    users: Sequence[str] | None = None,
    pca_components: int = 100,
    random_state: int = 42,
) -> pd.DataFrame:
    """Pooled per-position stability recomputed on every ESP subset in ``variants``."""
    tables = []
    for label, esps in variants.items():
        result = fingerprint_stability(
            df,
            train_mask=train_mask,
            test_masks=test_masks,
            users=users,
            columns=esp_feature_columns(df, esps),
            pca_components=pca_components,
            random_state=random_state,
        )
        positions = result["positions"]
        tables.append(positions.loc[positions["user"].eq("all")].assign(variant=label))
    return pd.concat(tables, ignore_index=True)


def ablation_rank_agreement(
    ablation: pd.DataFrame,
    *,
    reference: str = "All ESPs",
    test_set: str = "cross",
    metrics: Sequence[str] = ("home_score", "displacement_ratio"),
) -> pd.DataFrame:
    """Spearman rho between each variant's per-position ranking and the reference's."""
    frame = ablation.loc[ablation["test_set"].eq(test_set)]
    wide = {
        metric: frame.pivot_table(index="location", columns="variant", values=metric)
        for metric in metrics
    }
    rows = []
    for variant in dict.fromkeys(frame["variant"]):
        row = {"variant": variant}
        for metric, table in wide.items():
            row[f"{metric}_rho"] = float(spearmanr(table[reference], table[variant]).statistic)
            row[f"{metric}_mean"] = float(table[variant].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def esp_position_shift(
    df: pd.DataFrame,
    *,
    train_mask: pd.Series,
    test_masks: dict[str, pd.Series],
    users: Sequence[str] | None = None,
) -> pd.DataFrame:
    """How much more each anchor's view of a position changes across than within sessions.

    Per ESP (all feature families, z-scored with training-row statistics) and per
    (user, location): the RMS distance from the training-block mean of the same
    recording to the ``within`` mean (held-out blocks) and to the ``cross`` mean
    (Trial 02). ``ratio = cross / within``; per location it is the geometric mean over
    volunteers. 1 means the session change is no larger than the change inside one
    recording.
    """
    train_mask = train_mask.reindex(df.index, fill_value=False).astype(bool)
    meta = _normalized_metadata(df)
    wanted = None if users is None else {normalize_two_digit_id(user) for user in users}
    sets = {"train": train_mask} | {
        name: mask.reindex(df.index, fill_value=False).astype(bool)
        for name, mask in test_masks.items()
    }
    tables = []
    for esp in sorted(ESP_BANDS):
        columns = esp_feature_columns(df, [esp])
        if not columns:
            continue
        values = df[columns].to_numpy(dtype=float)
        mean = np.nanmean(values[train_mask.to_numpy()], axis=0)
        scale = np.nanstd(values[train_mask.to_numpy()], axis=0)
        z = np.nan_to_num((values - mean) / np.where(scale > 0, scale, 1.0))
        means = {}
        for name, mask in sets.items():
            keys = meta.loc[mask, ["user", "location"]]
            means[name] = (
                pd.DataFrame(z[mask.to_numpy()])
                .groupby([keys["user"].to_numpy(), keys["location"].to_numpy()])
                .mean()
            )
        reference = means["train"]
        distances = {}
        for name in test_masks:
            common = means[name].index.intersection(reference.index)
            diff = means[name].loc[common].to_numpy() - reference.loc[common].to_numpy()
            distances[name] = pd.Series(np.sqrt((diff**2).mean(axis=1)), index=common)
        table = pd.DataFrame(distances).dropna().rename_axis(["user", "location"]).reset_index()
        if wanted is not None:
            table = table.loc[table["user"].isin(wanted)]
        table["ratio"] = table["cross"] / table["within"].clip(lower=_EPS)
        table["esp"] = esp
        table["band"] = ESP_BANDS[esp]
        tables.append(table)
    per_user = pd.concat(tables, ignore_index=True)
    return (
        per_user.assign(log_ratio=np.log(per_user["ratio"]))
        .groupby(["location", "esp", "band"])
        .agg(within=("within", "mean"), cross=("cross", "mean"), log_ratio=("log_ratio", "mean"))
        .assign(ratio=lambda table: np.exp(table["log_ratio"]))
        .drop(columns="log_ratio")
        .reset_index()
    )


def partial_spearman(x: pd.Series, y: pd.Series, control: pd.Series) -> float:
    """Spearman correlation of ``x`` and ``y`` with a linear rank effect of ``control`` removed."""
    ranks = pd.DataFrame({"x": x, "y": y, "z": control}).dropna().rank()
    if len(ranks) < 4:  # noqa: PLR2004
        return np.nan
    z = np.column_stack([np.ones(len(ranks)), ranks["z"].to_numpy()])
    residuals = [
        ranks[name].to_numpy() - z @ np.linalg.lstsq(z, ranks[name].to_numpy(), rcond=None)[0]
        for name in ("x", "y")
    ]
    return float(np.corrcoef(*residuals)[0, 1])


def pairwise_time_space_table(
    coords: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    trial: str = "01",
) -> pd.DataFrame:
    """Every pair of positions of one volunteer and session: fingerprint, space and time gaps.

    ``coords`` is ``fingerprint_stability(...)["coords"]``; each position's centroid uses
    all of its ``trial`` windows (training and held-out blocks). ``schedule`` comes from
    ``data_quality.recording_schedule``; pairs involving an off-day recording are dropped.
    """
    from scipy.spatial.distance import pdist, squareform  # noqa: PLC0415

    trial_id = normalize_two_digit_id(trial)
    dims = [column for column in coords.columns if column.startswith("dim")]
    frame = coords.loc[coords["trial"].eq(trial_id)]
    starts = schedule.loc[schedule["trial"].eq(trial_id) & schedule["same_day_as_z0"]].set_index(
        ["user", "location"]
    )["start"]
    rows = []
    for user, group in frame.groupby("user"):
        centroids = group.groupby("location")[dims].mean()
        labels = [label for label in centroids.index if (user, label) in starts.index]
        distances = squareform(pdist(centroids.loc[labels].to_numpy()))
        for i, first in enumerate(labels):
            for j in range(i + 1, len(labels)):
                second = labels[j]
                minutes = abs((starts[(user, first)] - starts[(user, second)]).total_seconds())
                rows.append(
                    {
                        "user": user,
                        "location_a": first,
                        "location_b": second,
                        "fingerprint_distance": float(distances[i, j]),
                        "grid_distance": location_distance_error(first, second),
                        "minutes_apart": minutes / 60,
                        "same_room": room_label_for_location(first)
                        == room_label_for_location(second),
                    }
                )
    return pd.DataFrame(rows)


def time_space_correlations(pairs: pd.DataFrame) -> pd.DataFrame:
    """Plain and partial Spearman correlations of fingerprint distance with space and time."""
    rows = []
    for user, group in [("all", pairs), *pairs.groupby("user")]:
        fingerprint = group["fingerprint_distance"]
        space, time = group["grid_distance"], group["minutes_apart"]
        rows.append(
            {
                "user": user,
                "pairs": len(group),
                "rho_space": float(spearmanr(fingerprint, space).statistic),
                "rho_time": float(spearmanr(fingerprint, time).statistic),
                "rho_space_time": float(spearmanr(space, time).statistic),
                "partial_space_given_time": partial_spearman(fingerprint, space, time),
                "partial_time_given_space": partial_spearman(fingerprint, time, space),
            }
        )
    return pd.DataFrame(rows)


def schedule_performance_table(
    scores: pd.DataFrame,
    schedule: pd.DataFrame,
    *,
    test_set: str = "cross",
    trials: tuple[str, str] = ("01", "02"),
) -> pd.DataFrame:
    """Per (volunteer, position) cross-session scores next to when it was recorded.

    For each trial ``t`` the timing columns are ``order_t<t>``, ``minutes_to_z0_t<t>``
    and ``after_break_t<t>`` from ``recording_schedule``.
    """
    per_user = scores.loc[scores["test_set"].eq(test_set) & scores["user"].ne("all")]
    table = per_user[["user", "location", "room", "recall", "f1", "mean_error"]].copy()
    for trial in trials:
        trial_id = normalize_two_digit_id(trial)
        timing = schedule.loc[
            schedule["trial"].eq(trial_id),
            ["user", "location", "order", "minutes_to_z0", "after_break", "after_z0"],
        ].rename(
            columns={
                name: f"{name}_t{trial_id}"
                for name in ("order", "minutes_to_z0", "after_break", "after_z0")
            }
        )
        table = table.merge(timing, on=["user", "location"], how="left")
    return table


def schedule_correlations(
    table: pd.DataFrame,
    *,
    timings: Sequence[str] = ("minutes_to_z0_t01", "minutes_to_z0_t02"),
    metrics: Sequence[str] = ("mean_error", "f1"),
) -> pd.DataFrame:
    """Spearman rho of each timing variable with each score, per volunteer and pooled."""
    rows = [
        {"user": user, "timing": timing, "metric": metric}
        | _spearman_row(group[timing].astype(float), group[metric].astype(float))
        for user, group in [("all", table), *table.groupby("user")]
        for timing in timings
        for metric in metrics
    ]
    return pd.DataFrame(rows)


def pooled_trial_profiles(
    df: pd.DataFrame,
    *,
    position: str,
    users: Sequence[str],
    trials: Sequence[str] = ("01", "02"),
    labels: dict[str, str] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Mean and SD fingerprint of one position per trial, pooling the windows of ``users``.

    Keys are ``labels[trial]`` (default ``"Trial XX"``), ready for
    ``plot_fingerprint_facets``.
    """
    from utils.fingerprint import organize_fingerprint  # noqa: PLC0415

    meta = _normalized_metadata(df)
    wanted = {normalize_two_digit_id(user) for user in users}
    columns = fingerprint_feature_columns(df)
    means: dict[str, pd.DataFrame] = {}
    sds: dict[str, pd.DataFrame] = {}
    for trial in trials:
        trial_id = normalize_two_digit_id(trial)
        mask = (
            meta["location"].eq(normalize_position(position))
            & meta["trial"].eq(trial_id)
            & meta["user"].isin(wanted)
        )
        if not mask.any():
            continue
        label = (labels or {}).get(trial_id, f"Trial {trial_id}")
        rows = df.loc[mask, columns]
        means[label] = organize_fingerprint(rows.mean(axis=0))
        sds[label] = organize_fingerprint(rows.std(axis=0, ddof=1))
    return means, sds

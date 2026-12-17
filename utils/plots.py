from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from scipy.stats import spearmanr

from utils.csi_processing import process_magnitude_data
from utils.fingerprint import FEATURE_LABELS, canonical_feature_family, resolve_esps
from utils.results import room_label_for_location

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.patches import Ellipse

# Callables run on every finished figure before it is saved/shown/closed; used by
# utils.report.NotebookReport.capture to collect figures for the PDF report.
FIGURE_HOOKS: list[Callable[[Figure], None]] = []

LOCATION_PATTERN = re.compile(r"^(?P<row>[A-Z])[-_ ]?(?P<column>\d+)$")
EMPTY_ROOM_LOCATION = "Z-0"
BAND_ORDER = ("2.4 GHz", "5 GHz", "Fusion")
FLOOR_PLAN_ROWS = "ABCDEF"
ROOM_PATCH_COLORS = {
    1: "#d6eaf8",
    2: "#d5f5e3",
    3: "#fef9e7",
    0: "#f2f3f4",
}
# Colour-blind-safe sequential maps for the floor-plan metrics: "brighter is better"
# for both, so low accuracy / high error share the dark end of their own map.
FLOOR_PLAN_ACCURACY_CMAP = "viridis"
FLOOR_PLAN_ERROR_CMAP = "viridis_r"
# Diverging map for Block-minus-LOVO accuracy differences, reversed so a large
# positive value (severe LOVO degradation relative to Block) reads as red, zero as
# white, and LOVO outperforming Block as blue.
FLOOR_PLAN_DIFF_CMAP = "RdBu_r"
# Sequential map for the Block-vs-LOVO accuracy *decrease*, used where every value
# is one-signed (Block never worse than LOVO) so a diverging scale would waste half
# its range on unused negative values.
FLOOR_PLAN_DECREASE_CMAP = "Reds"
# Okabe-Ito colour-blind-safe qualitative palette (orange, sky blue, bluish green,
# vermillion, blue, reddish purple) paired with distinct marker shapes so series
# stay distinguishable without relying on colour alone.
VOLUNTEER_COLORS = (
    "#E69F00",
    "#56B4E9",
    "#009E73",
    "#D55E00",
    "#0072B2",
    "#CC79A7",
)
VOLUNTEER_MARKERS = ("o", "s", "^", "D", "v", "P")


def _band_color_map(band_order: Sequence[str]) -> dict[str, str]:
    """Return a stable band-to-colour mapping shared by every CDF triptych."""
    return dict(zip(band_order, plt.rcParams["axes.prop_cycle"].by_key()["color"]))


CsiMap = dict[str, dict[str, dict[str, dict[str, dict[str, np.ndarray]]]]]
CsiStageMaps = dict[str, CsiMap]
SelectedMagnitudeStages = dict[str, tuple[np.ndarray, np.ndarray]]
SelectedEntry = tuple[str, np.ndarray | None]
SelectedTrialGroup = tuple[str, str, str, str, list[SelectedEntry]]
CSI_LOCATION_PATTERN = re.compile(
    r"^(?:(?P<letter>[A-G])(?:-)?(?P<number>[1-9]|1[0-4])|Z-?0)$",
)
LOW_FREQUENCY_ESP_IDS = range(1, 11)
HIGH_FREQUENCY_ESP_OFFSET = 10
DB_EPSILON = 1e-12
EMPTY_ROOM_LOCATION_KEY = "location_Z-0"
MAGNITUDE_DIMS = 2
VISUALIZATION_MIN_DB = -80.0
INVALID_AXIS_MESSAGE = "axis must be 'x' or 'y'."
INVALID_STRIDE_MESSAGE = "Strides must be at least 1."


RASTER_DPI = 600  # PNG figures: print quality at article size


def save_figure(fig: plt.Figure, path: str | Path, kind: str = "vector") -> Path:
    """Save a figure and return the resulting output path."""
    output = Path(path)
    save_options = {}
    if kind == "vector":
        output = output.with_suffix(".pdf")
        save_options = {
            "format": "pdf",
            "bbox_inches": "tight",
            "facecolor": "white",
        }
    elif kind == "raster":
        output = output.with_suffix(".png")
        save_options = {
            "format": "png",
            "dpi": RASTER_DPI,
            "bbox_inches": "tight",
            "facecolor": "white",
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, **save_options)
    return output


def plot_localization_error_cdf_by_model(
    predictions: pd.DataFrame,
    *,
    dataset: str,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot one distance-error CDF curve per model for a single band."""
    _validate_columns(predictions, {"dataset", "model", "distance_error"})
    dataset_predictions = predictions.loc[predictions["dataset"] == dataset]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    plotted = False
    for model_name, model_predictions in dataset_predictions.groupby("model", sort=False):
        errors = _numeric_distance_errors(model_predictions)
        if errors.empty:
            continue
        values = np.sort(errors.to_numpy(dtype=float))
        cdf = np.arange(1, values.size + 1) / values.size
        ax.plot(values, cdf, linewidth=2, label=str(model_name))
        plotted = True

    if plotted:
        ax.legend(title="Model")
    else:
        ax.text(0.5, 0.5, "No valid distance errors", ha="center", va="center")
    ax.set_title(f"{dataset} - localization error CDF by model")
    ax.set_xlabel("Distance error (m)")
    ax.set_ylabel("Cumulative probability")
    ax.set_ylim(0, 1.02)
    ax.grid(visible=True, alpha=0.3)
    _save_and_show(fig, save_path, show=show)


def plot_band_error_cdf(
    predictions: pd.DataFrame,
    *,
    model_label: str,
    split_modes: tuple[str, ...],
    band_order: Sequence[str] = BAND_ORDER,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot one distance-error CDF curve per band for a single model."""
    _validate_columns(predictions, {"dataset", "split", "distance_error"})
    splits = [split for split in split_modes if split in set(predictions["split"].astype(str))]

    for split in splits:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        split_predictions = predictions.loc[predictions["split"] == split]
        plotted = False
        for band in [band for band in band_order if band in set(split_predictions["dataset"])]:
            errors = _numeric_distance_errors(
                split_predictions.loc[split_predictions["dataset"] == band],
            )
            if errors.empty:
                continue
            values = np.sort(errors.to_numpy(dtype=float))
            cdf = np.arange(1, values.size + 1) / values.size
            ax.plot(values, cdf, linewidth=2, label=band)
            plotted = True

        if plotted:
            ax.legend(title="Band")
        else:
            ax.text(0.5, 0.5, "No valid distance errors", ha="center", va="center")
        ax.set_title(f"{split} split")
        ax.set_xlabel("Distance error (m)")
        ax.set_ylabel("Cumulative probability")
        ax.set_ylim(0, 1.02)
        ax.grid(visible=True, alpha=0.3)
        fig.suptitle(f"Position error CDF by frequency band - {model_label}")
        fig.tight_layout()
        output = None
        if save_path is not None:
            output = Path(save_path) / f"cdf_{_slugify(model_label)}_all-bands_{split}.pdf"
        _save_and_show(fig, output, show=show)


def plot_model_band_error_boxplot(
    predictions: pd.DataFrame,
    *,
    models: Sequence[str],
    bands: Sequence[str],
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot distance-error boxplots grouped by model and band."""
    _validate_columns(predictions, {"model", "dataset", "distance_error"})
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels: list[str] = []
    values: list[np.ndarray] = []

    for model in models:
        for band in bands:
            errors = _numeric_distance_errors(
                predictions.loc[(predictions["model"] == model) & (predictions["dataset"] == band)],
            )
            if not errors.empty:
                labels.append(f"{model}\n{band}")
                values.append(errors.to_numpy(dtype=float))

    if values:
        ax.boxplot(values, showmeans=True, meanline=True)
        ax.set_xticks(np.arange(1, len(labels) + 1), labels)
    else:
        ax.text(0.5, 0.5, "No distance errors", ha="center", va="center")
    ax.set_ylabel("Distance error (m)")
    ax.grid(axis="y", alpha=0.3)
    _save_and_show(fig, save_path, show=show)


def plot_global_position_confusion_matrix(
    predictions: pd.DataFrame,
    *,
    dataset: str,
    normalize: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot true vs predicted position labels for a global classifier."""
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    _validate_columns(predictions, {"dataset", "true_location", "pred_location"})
    filtered = predictions.loc[predictions["dataset"] == dataset]
    if filtered.empty:
        print(f"No predictions found for dataset {dataset!r}.")
        return

    labels = _location_values(filtered["true_location"], filtered["pred_location"])
    matrix = confusion_matrix(
        filtered["true_location"],
        filtered["pred_location"],
        labels=labels,
        normalize=normalize,
    )
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels)
    width = max(5, min(18, 0.45 * len(labels) + 3))
    height = max(4, min(16, 0.45 * len(labels) + 2))
    fig, ax = plt.subplots(figsize=(width, height))
    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=True,
        values_format=".2f" if normalize is not None else "d",
    )
    ax.set_title(f"{dataset} - global position confusion matrix")
    ax.tick_params(axis="x", labelrotation=45)
    _save_and_show(fig, save_path, show=show)


def plot_position_confusion_by_true_room(
    predictions: pd.DataFrame,
    *,
    dataset: str,
    normalize: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot one position confusion matrix per true room."""
    _validate_columns(predictions, {"dataset", "true_room"})
    dataset_predictions = predictions.loc[predictions["dataset"] == dataset]
    output_dir = Path(save_path) if save_path is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    for room in sorted(dataset_predictions["true_room"].dropna().unique()):
        room_predictions = dataset_predictions.loc[dataset_predictions["true_room"] == room]
        output = output_dir / f"confusion_room_{room}.pdf" if output_dir is not None else None
        plot_global_position_confusion_matrix(
            room_predictions,
            dataset=dataset,
            normalize=normalize,
            save_path=output,
            show=show,
        )


def _floor_plan_figsize(n_rows: int, n_cols: int) -> tuple[float, float]:
    """Return a compact single-panel figure size that stays legible at page width."""
    width = min(11.0, max(7.0, n_cols * 0.5 + 2.5))
    height = max(4.5, n_rows * 0.55 + 1.5)
    return width, height


def _render_floor_plan_panel(  # ruff: ignore[PLR0913]
    records,
    *,
    metric_key: str,
    cmap_name: str,
    norm,
    metric_label: str,
    fmt_fn,
    annotate: bool,
    n_rows: int,
    n_cols: int,
) -> plt.Figure:
    """Draw and return a single-metric floor-plan figure with its colour bar."""
    import matplotlib.patches as mpatches

    cmap = plt.colormaps[cmap_name] if isinstance(cmap_name, str) else cmap_name
    fig, ax = plt.subplots(figsize=_floor_plan_figsize(n_rows, n_cols))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    _draw_floor_background(ax, n_rows, n_cols, mpatches)
    _draw_floor_metric_cells(ax, records, metric_key, cmap, norm, annotate, fmt_fn, mpatches)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([str(index + 1) for index in range(n_cols)], fontsize=9)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(list(FLOOR_PLAN_ROWS), fontsize=9)
    ax.set_xlabel("Floor-plan column", fontsize=10.5)
    ax.set_ylabel("Floor-plan row", fontsize=10.5)
    ax.set_aspect("equal")
    scalar_mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    scalar_mappable.set_array([])
    colorbar = fig.colorbar(scalar_mappable, ax=ax, shrink=0.82, pad=0.03)
    colorbar.set_label(metric_label, fontsize=10)
    colorbar.ax.tick_params(labelsize=9)
    return fig


def plot_floor_plan_heatmap(
    predictions: pd.DataFrame,
    *,
    title: str = "",
    annotate: bool = True,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Save one floor-plan figure each for position accuracy and mean distance error.

    Each metric is rendered as its own single-panel figure (rather than one wide
    two-panel figure) so cell values and axes stay legible at dissertation page
    width. No in-figure title is drawn; identify the figure in its caption instead.
    ``title`` is accepted for backward compatibility but is no longer rendered.
    """
    del title
    from matplotlib.colors import Normalize

    _validate_columns(predictions, {"true_location", "pred_location", "distance_error"})
    records = _floor_plan_records(predictions)
    if not records:
        print("No valid location data for floor plan heatmap.")
        return

    max_col = max(record["col_idx"] for record in records)
    n_rows = len(FLOOR_PLAN_ROWS)
    n_cols = max_col + 1
    # Use the true maximum so the colour bar always spans every plotted cell; a
    # percentile cap would visually clip outlier positions off the top of the scale.
    all_errors = [record["mean_error"] for record in records if not np.isnan(record["mean_error"])]
    error_vmax = float(np.nanmax(all_errors)) if all_errors else 1.0
    metrics = [
        (
            "accuracy",
            FLOOR_PLAN_ACCURACY_CMAP,
            Normalize(vmin=0.0, vmax=1.0),
            "Position accuracy",
            lambda value: f"{value:.0%}",
            "position_accuracy",
        ),
        (
            "mean_error",
            FLOOR_PLAN_ERROR_CMAP,
            Normalize(vmin=0.0, vmax=error_vmax),
            "Mean distance error (m)",
            lambda value: f"{value:.2f}",
            "mean_distance_error",
        ),
    ]
    for metric_key, cmap_name, norm, metric_label, fmt_fn, filename_suffix in metrics:
        fig = _render_floor_plan_panel(
            records,
            metric_key=metric_key,
            cmap_name=cmap_name,
            norm=norm,
            metric_label=metric_label,
            fmt_fn=fmt_fn,
            annotate=annotate,
            n_rows=n_rows,
            n_cols=n_cols,
        )
        output = None
        if save_path is not None:
            base = Path(save_path)
            output = base.with_name(f"{base.stem}_{filename_suffix}.pdf")
        _save_and_show(fig, output, show=show)


def _floor_plan_records(predictions: pd.DataFrame) -> list[dict[str, float]]:
    """Aggregate accuracy and distance error for each valid floor-plan position.

    When per-row ``held_out_user`` labels are present (LOVO), each position's value
    is the equally weighted mean across held-out volunteers rather than a pooled
    per-window average, so volunteers with more windows at a position do not
    dominate it.
    """
    # Block and LOVO predictions are often concatenated upstream into one frame with
    # a union schema, so a block-only slice can still carry a "held_out_user" column
    # that is entirely NaN; require an actual populated value before using it.
    has_folds = (
        "held_out_user" in predictions.columns and predictions["held_out_user"].notna().any()
    )
    records = []
    for location, group in predictions.groupby("true_location"):
        match = LOCATION_PATTERN.fullmatch(_normalize_location_label(location))
        if match is None:
            continue
        row_letter = match.group("row")
        if row_letter not in FLOOR_PLAN_ROWS:
            continue
        if has_folds:
            fold_accuracies = []
            fold_mean_errors = []
            for _, fold_group in group.groupby("held_out_user"):
                fold_accuracies.append(
                    float((fold_group["true_location"] == fold_group["pred_location"]).mean()),
                )
                fold_errors = _numeric_distance_errors(fold_group)
                if not fold_errors.empty:
                    fold_mean_errors.append(float(fold_errors.mean()))
            accuracy = float(np.mean(fold_accuracies)) if fold_accuracies else np.nan
            mean_error = float(np.mean(fold_mean_errors)) if fold_mean_errors else np.nan
        else:
            errors = _numeric_distance_errors(group)
            accuracy = float((group["true_location"] == group["pred_location"]).mean())
            mean_error = float(errors.mean()) if not errors.empty else np.nan
        records.append(
            {
                "row_idx": FLOOR_PLAN_ROWS.index(row_letter),
                "col_idx": int(match.group("column")) - 1,
                "accuracy": accuracy,
                "mean_error": mean_error,
            },
        )
    return records


def _draw_floor_background(ax, n_rows: int, n_cols: int, mpatches) -> None:
    """Draw room-colored floor-plan cells and their grid lines."""
    for col_i in range(n_cols):
        for row_i in range(n_rows):
            room = _room_id(chr(ord("A") + row_i), col_i + 1)
            ax.add_patch(
                mpatches.Rectangle(
                    (col_i - 0.5, row_i - 0.5),
                    1.0,
                    1.0,
                    linewidth=0,
                    facecolor=ROOM_PATCH_COLORS.get(room, "#f2f3f4"),
                    zorder=0,
                ),
            )
    for row_i in range(n_rows + 1):
        ax.axhline(row_i - 0.5, color="gray", linewidth=0.3, alpha=0.4, zorder=0)
    for col_i in range(n_cols + 1):
        ax.axvline(col_i - 0.5, color="gray", linewidth=0.3, alpha=0.4, zorder=0)


def _draw_floor_metric_cells(
    ax,
    records,
    metric_key,
    cmap,
    norm,
    annotate,
    fmt_fn,
    mpatches,
) -> None:
    """Overlay colored and optionally annotated metric cells on a floor plan."""
    for record in records:
        row_idx = record["row_idx"]
        col_idx = record["col_idx"]
        value = record[metric_key]
        face_color = (0.8, 0.8, 0.8, 1.0) if np.isnan(value) else tuple(cmap(norm(value)))
        ax.add_patch(
            mpatches.Rectangle(
                (col_idx - 0.45, row_idx - 0.45),
                0.9,
                0.9,
                linewidth=0.5,
                edgecolor="white",
                facecolor=face_color,
                zorder=1,
            ),
        )
        if annotate and not np.isnan(value):
            brightness = 0.299 * face_color[0] + 0.587 * face_color[1] + 0.114 * face_color[2]
            ax.text(
                col_idx,
                row_idx,
                fmt_fn(value),
                ha="center",
                va="center",
                fontsize=7,
                color="black" if brightness > 0.5 else "white",
                zorder=2,
            )


def _room_id(row_letter: str, col_num: int) -> int:
    """Map a floor-plan grid coordinate to its room identifier."""
    if row_letter in "ABCDEF" and col_num in range(1, 10):
        return 1
    if (row_letter == "A" and col_num in {13, 14}) or (
        row_letter in "BC" and col_num in range(10, 15)
    ):
        return 2
    if row_letter in "EF" and col_num in range(10, 14):
        return 3
    return 0


def _location_values(*location_series: pd.Series) -> list[str]:
    """Return unique location labels in physical grid order."""
    locations = {
        str(location) for series in location_series for location in series.dropna().unique()
    }
    return sorted(locations, key=_location_sort_key)


def _location_sort_key(location: str) -> tuple[int, str, int | str]:
    """Return a stable grid-aware sort key for a location label."""
    normalized = _normalize_location_label(location)
    if normalized == EMPTY_ROOM_LOCATION:
        return (1, "Z", 0)
    match = LOCATION_PATTERN.fullmatch(normalized)
    if match is None:
        return (2, normalized, normalized)
    return (0, match.group("row"), int(match.group("column")))


def _normalize_location_label(location: object) -> str:
    """Normalize a location value to its uppercase grid label."""
    return str(location).strip().upper().removeprefix("LOCATION_")


def _numeric_distance_errors(predictions: pd.DataFrame) -> pd.Series:
    """Return valid numeric distance-error values from prediction rows."""
    return pd.to_numeric(predictions["distance_error"], errors="coerce").dropna()


def _slugify(value: str) -> str:
    """Convert a display value to a compact filename-safe slug."""
    return value.lower().replace(".", "-").replace(" ", "-").strip("-")


def _validate_columns(df: pd.DataFrame, required_columns: set[str]) -> None:
    """Raise a clear error when plotting data lacks required columns."""
    missing = sorted(required_columns - set(df.columns))
    if missing:
        msg = f"Missing required columns: {', '.join(missing)}"
        raise ValueError(msg)


def _save_and_show(fig, save_path: str | Path | None, *, show: bool = True) -> None:
    """Finalize a figure, optionally save it, and either display or close it."""
    # constrained_layout already resolves spacing (and is required for a colour bar
    # shared across multiple axes); calling tight_layout on top of it only warns.
    if not fig.get_constrained_layout():
        fig.tight_layout()
    for hook in tuple(FIGURE_HOOKS):
        hook(fig)
    if save_path is not None:
        kind = "raster" if Path(save_path).suffix.lower() == ".png" else "vector"
        output = save_figure(fig, save_path, kind=kind)
        print(f"[plots] saved {output}.")
    if show:
        plt.show()
    else:
        # Non-interactive/batch runs must not accumulate open figures.
        plt.close(fig)


def plot_lovo_fold_spread(
    lovo_per_fold: pd.DataFrame,
    *,
    bands: Sequence[str],
    model: str = "RF",
    save_path: str | Path | None = None,
    ax: Axes | None = None,
) -> None:
    """Plot held-out-user position accuracy spread for the selected model."""
    _validate_columns(
        lovo_per_fold,
        {"model", "dataset", "held_out_user", "position_accuracy"},
    )
    model_key = str(model).casefold()
    filtered = lovo_per_fold.loc[lovo_per_fold["model"].astype(str).str.casefold() == model_key]
    supplied_ax = ax is not None
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 4.2))
    else:
        fig = ax.figure
    values = []
    labels = []
    positions = []
    for index, band in enumerate(bands, start=1):
        band_values = pd.to_numeric(
            filtered.loc[
                filtered["dataset"].astype(str).str.casefold() == str(band).casefold(),
                "position_accuracy",
            ],
            errors="coerce",
        ).dropna()
        if band_values.empty:
            continue
        values.append(band_values.to_numpy(dtype=float))
        labels.append(band)
        positions.append(index)

    if values:
        ax.boxplot(values, positions=positions, widths=0.45)
        ax.set_xticks(positions, labels)
        for position, band_values in zip(positions, values):
            offsets = np.linspace(-0.08, 0.08, num=len(band_values))
            ax.scatter(
                np.full(len(band_values), position) + offsets,
                band_values,
                color="black",
                s=28,
                zorder=3,
            )
    else:
        ax.text(0.5, 0.5, "No LOVO fold metrics", ha="center", va="center")
    ax.set_ylabel("Position accuracy")
    ax.set_title(f"LOVO held-out-user spread - {model}")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", alpha=0.3)
    if not supplied_ax:
        _save_and_show(fig, save_path)


def plot_block_vs_lovo_position_accuracy(
    global_summary: pd.DataFrame,
    lovo_summary: pd.DataFrame,
    *,
    bands: Sequence[str],
    model: str = "RF",
    save_path: str | Path | None = None,
) -> None:
    """Plot block position accuracy beside LOVO fold-mean accuracy."""
    model_key = str(model).casefold()
    rows = []
    for band in bands:
        block_row = global_summary.loc[
            (global_summary["model"].astype(str).str.casefold() == model_key)
            & (global_summary["dataset"] == band)
            & (global_summary["split"] == "block")
        ]
        lovo_row = lovo_summary.loc[
            (lovo_summary["model"].astype(str).str.casefold() == model_key)
            & (lovo_summary["dataset"] == band)
        ]
        if block_row.empty or lovo_row.empty:
            continue
        rows.append(
            {
                "dataset": band,
                "block": float(block_row.iloc[0]["position_accuracy"]),
                "lovo": float(lovo_row.iloc[0]["position_accuracy_mean"]),
            },
        )

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    if rows:
        x = np.arange(len(rows))
        width = 0.35
        block_values = np.array([row["block"] for row in rows])
        lovo_values = np.array([row["lovo"] for row in rows])
        ax.bar(x - width / 2, block_values, width, label="Block")
        ax.bar(x + width / 2, lovo_values, width, label="LOVO mean")
        for index, (block_value, lovo_value) in enumerate(zip(block_values, lovo_values)):
            gap = block_value - lovo_value
            ax.text(
                index,
                max(block_value, lovo_value) + 0.025,
                f"gap {gap:+.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([row["dataset"] for row in rows])
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Need both block and LOVO RF results", ha="center", va="center")
    ax.set_ylabel("Position accuracy")
    ax.set_title(f"Block vs LOVO cross-user generalization cost - {model}")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3)
    _save_and_show(fig, save_path)


def _fold_cdf_mean_std(
    errors_by_fold: dict[str, np.ndarray],
    grid: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Average independent per-fold empirical CDFs on a shared error grid."""
    fold_cdfs = []
    for fold_errors in errors_by_fold.values():
        if fold_errors.size == 0:
            continue
        sorted_errors = np.sort(fold_errors)
        counts = np.searchsorted(sorted_errors, grid, side="right")
        fold_cdfs.append(counts / sorted_errors.size)
    if not fold_cdfs:
        return None, None
    stacked = np.vstack(fold_cdfs)
    return stacked.mean(axis=0), stacked.std(axis=0)


def plot_lovo_cdf_triptych(
    predictions: pd.DataFrame,
    *,
    models: Sequence[str],
    band_order: Sequence[str] = BAND_ORDER,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot one LOVO CDF panel per model, comparing bands on common axes.

    When per-row ``held_out_user`` labels are available, each panel shows the
    equally weighted mean CDF across held-out volunteers with a +/-1 SD band.
    Otherwise it falls back to the pooled CDF across all LOVO predictions.
    """
    _validate_columns(predictions, {"dataset", "model", "distance_error", "split_mode"})
    lovo_predictions = predictions.loc[predictions["split_mode"].astype(str) == "lovo"]
    all_errors = _numeric_distance_errors(lovo_predictions)
    if lovo_predictions.empty or all_errors.empty:
        print("No LOVO predictions available for the CDF triptych.")
        return

    has_fold_errors = (
        "held_out_user" in lovo_predictions.columns
        and lovo_predictions["held_out_user"].notna().any()
    )
    x_max = float(all_errors.max()) * 1.02
    grid = np.linspace(0.0, x_max, 250)
    band_colors = _band_color_map(band_order)

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(4.6 * len(models), 4.7),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    legend_handles: dict[str, object] = {}
    any_plotted = False

    for ax, model in zip(axes, models):
        model_predictions = lovo_predictions.loc[lovo_predictions["model"] == model]
        panel_plotted = False
        for band in band_order:
            band_predictions = model_predictions.loc[model_predictions["dataset"] == band]
            if band_predictions.empty:
                continue
            color = band_colors.get(band)
            if has_fold_errors:
                errors_by_fold = {
                    str(fold): _numeric_distance_errors(fold_group).to_numpy(dtype=float)
                    for fold, fold_group in band_predictions.groupby("held_out_user", sort=True)
                }
                mean_cdf, std_cdf = _fold_cdf_mean_std(errors_by_fold, grid)
                if mean_cdf is None:
                    continue
                (line,) = ax.plot(grid, mean_cdf, linewidth=2, label=band, color=color)
                ax.fill_between(
                    grid,
                    np.clip(mean_cdf - std_cdf, 0.0, 1.0),
                    np.clip(mean_cdf + std_cdf, 0.0, 1.0),
                    color=line.get_color(),
                    alpha=0.18,
                    linewidth=0,
                )
            else:
                errors = _numeric_distance_errors(band_predictions)
                if errors.empty:
                    continue
                values = np.sort(errors.to_numpy(dtype=float))
                cdf = np.arange(1, values.size + 1) / values.size
                (line,) = ax.plot(
                    values,
                    cdf,
                    linewidth=2,
                    label=f"{band} (pooled)",
                    color=color,
                )
            legend_handles.setdefault(band, line)
            panel_plotted = True
            any_plotted = True
        ax.set_title(model, fontsize=11.5)
        if not panel_plotted:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Distance error (m)")
        ax.grid(alpha=0.3)

    if not any_plotted:
        plt.close(fig)
        print("No LOVO predictions available for the CDF triptych.")
        return

    axes[0].set_ylabel("Cumulative probability")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlim(0, x_max)

    pooled_note = "" if has_fold_errors else " - pooled across the six folds"
    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        title="Band",
        loc="lower center",
        ncol=len(legend_handles) or 1,
        bbox_to_anchor=(0.5, -0.10),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.16, 1, 0.94))
    _save_and_show(fig, save_path, show=show)


def plot_block_cdf_triptych(
    predictions: pd.DataFrame,
    *,
    models: Sequence[str],
    band_order: Sequence[str] = BAND_ORDER,
    split_mode: str = "block",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot one CDF panel per model, comparing bands on common axes.

    Used for both Temporal Block (default) and Cross Session, the two
    single-run splits; LOVO uses :func:`plot_lovo_cdf_triptych` instead for its
    fold-averaged +/-1 SD bands. Uses the same band colour mapping as
    :func:`plot_lovo_cdf_triptych`. No split label is drawn in the figure;
    identify the split in its caption.
    """
    _validate_columns(predictions, {"dataset", "model", "distance_error", "split_mode"})
    block_predictions = predictions.loc[predictions["split_mode"].astype(str) == split_mode]
    all_errors = _numeric_distance_errors(block_predictions)
    if block_predictions.empty or all_errors.empty:
        print(f"No {split_mode} predictions available for the CDF triptych.")
        return

    x_max = float(all_errors.max()) * 1.02
    band_colors = _band_color_map(band_order)

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(4.6 * len(models), 4.5),
        sharex=True,
        sharey=True,
    )
    axes = np.atleast_1d(axes)
    legend_handles: dict[str, object] = {}
    any_plotted = False

    for ax, model in zip(axes, models):
        model_predictions = block_predictions.loc[block_predictions["model"] == model]
        panel_plotted = False
        for band in band_order:
            errors = _numeric_distance_errors(
                model_predictions.loc[model_predictions["dataset"] == band],
            )
            if errors.empty:
                continue
            values = np.sort(errors.to_numpy(dtype=float))
            cdf = np.arange(1, values.size + 1) / values.size
            (line,) = ax.plot(values, cdf, linewidth=2, label=band, color=band_colors.get(band))
            legend_handles.setdefault(band, line)
            panel_plotted = True
            any_plotted = True
        ax.set_title(model, fontsize=11.5)
        if not panel_plotted:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlabel("Distance error (m)")
        ax.grid(alpha=0.3)

    if not any_plotted:
        plt.close(fig)
        print(f"No {split_mode} predictions available for the CDF triptych.")
        return

    axes[0].set_ylabel("Cumulative probability")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlim(0, x_max)

    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        title="Band",
        loc="lower center",
        ncol=len(legend_handles) or 1,
        bbox_to_anchor=(0.5, -0.1),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    _save_and_show(fig, save_path, show=show)


def _draw_user_metric_panel(  # ruff: ignore[PLR0913]
    ax: Axes,
    metrics: pd.DataFrame,
    *,
    bands: Sequence[str],
    model: str,
    metric_column: str,
    user_column: str,
    label_prefix: str,
    value_scale: float,
    y_label: str,
    y_lower: float,
    y_upper_floor: float,
    y_tick_step: float,
    show_legend: bool,
) -> bool:
    """Draw one per-user, per-band slope panel for a single metric.

    Shared by :func:`plot_lovo_volunteer_variability`'s two panels: each user
    keeps the same colour/marker across both, and a black marker shows the
    unweighted mean +/- 1 SD across users (never a pooled value). Returns
    whether anything was plotted.
    """
    model_key = str(model).casefold()
    filtered = metrics.loc[metrics["model"].astype(str).str.casefold() == model_key]
    band_labels = [band for band in bands if band in set(filtered["dataset"])]
    if not band_labels:
        ax.text(0.5, 0.5, "No fold metrics", ha="center", va="center", transform=ax.transAxes)
        return False

    x_positions = np.arange(len(band_labels))
    pivot = (
        filtered.pivot_table(index=user_column, columns="dataset", values=metric_column).reindex(
            columns=band_labels,
        )
        * value_scale
    )
    volunteers = sorted(pivot.index, key=str)
    for volunteer_idx, volunteer in enumerate(volunteers):
        values = pivot.loc[volunteer].to_numpy(dtype=float)
        valid = ~np.isnan(values)
        ax.plot(
            x_positions[valid],
            values[valid],
            marker=VOLUNTEER_MARKERS[volunteer_idx % len(VOLUNTEER_MARKERS)],
            markersize=5.5,
            linewidth=1.0,
            alpha=0.55,
            color=VOLUNTEER_COLORS[volunteer_idx % len(VOLUNTEER_COLORS)],
            label=f"{label_prefix} {volunteer}",
        )

    means = pivot.mean(axis=0).to_numpy(dtype=float)
    stds = pivot.std(axis=0).to_numpy(dtype=float)
    ax.errorbar(
        x_positions,
        means,
        yerr=stds,
        marker="D",
        markersize=6,
        linewidth=1.8,
        color="black",
        alpha=0.85,
        capsize=3,
        label="Mean ± SD",
        zorder=5,
    )

    finite_values = pivot.to_numpy(dtype=float)
    finite_values = finite_values[~np.isnan(finite_values)]
    y_upper = y_upper_floor
    if finite_values.size:
        y_upper = max(
            y_upper_floor,
            float(np.ceil(finite_values.max() / y_tick_step) * y_tick_step),
        )
    ax.set_ylim(y_lower, y_upper)
    ax.set_yticks(np.arange(y_lower, y_upper + y_tick_step * 0.01, y_tick_step))

    ax.set_xticks(x_positions, band_labels)
    ax.set_xlim(-0.4, len(band_labels) - 0.6)
    ax.set_ylabel(y_label)
    ax.grid(axis="y", alpha=0.3)
    if show_legend:
        ax.legend(fontsize=8, ncol=2, loc="best")
    return True


def plot_lovo_volunteer_variability(  # ruff: ignore[PLR0913]
    lovo_per_fold: pd.DataFrame,
    *,
    bands: Sequence[str],
    model: str = "RF",
    user_column: str = "held_out_user",
    label_prefix: str = "Volunteer",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot each user's position accuracy for one ML split.

    ``lovo_per_fold`` is a per-(model, dataset, ``user_column``) summary table
    containing one ``position_accuracy`` value per user-band pair. The users
    are never pooled: each point is one user's own metric. A single shared
    legend below the figure provides the per-user colour/marker mapping.
    """
    _validate_columns(
        lovo_per_fold,
        {"model", "dataset", user_column, "position_accuracy", "mean_distance_error"},
    )
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.6))
    plotted = _draw_user_metric_panel(
        ax,
        lovo_per_fold,
        bands=bands,
        model=model,
        metric_column="position_accuracy",
        user_column=user_column,
        label_prefix=label_prefix,
        value_scale=100.0,
        y_label="Position accuracy (%)",
        y_lower=0.0,
        y_upper_floor=35.0,
        y_tick_step=5.0,
        show_legend=False,
    )
    if not plotted:
        plt.close(fig)
        print("No fold metrics available for the user-variability plot.")
        return

    ax.set_title("Position accuracy", fontsize=11)
    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels_,
        fontsize=8.5,
        ncol=len(labels_) or 1,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save_and_show(fig, save_path, show=show)


def plot_block_vs_lovo_metrics(
    global_summary: pd.DataFrame,
    lovo_summary: pd.DataFrame,
    *,
    bands: Sequence[str],
    model: str = "RF",
    metrics: Sequence[tuple[str, str, str, bool]] = (
        ("position_accuracy", "Position accuracy", "Position accuracy (%)", True),
        ("mean_distance_error", "Mean distance error", "Mean distance error (m)", False),
    ),
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot block metrics beside LOVO fold-mean metrics, with LOVO fold-SD error bars.

    ``metrics`` entries are ``(column, panel_title, y_axis_label, as_percent)``; no
    overall figure title is drawn, per the dissertation's minimal-chrome convention.
    """
    model_key = str(model).casefold()
    block_rows = global_summary.loc[
        (global_summary["model"].astype(str).str.casefold() == model_key)
        & (global_summary["split"] == "block")
    ]
    lovo_rows = lovo_summary.loc[lovo_summary["model"].astype(str).str.casefold() == model_key]

    fig, axes = plt.subplots(1, len(metrics), figsize=(6.4 * len(metrics), 4.4))
    axes = np.atleast_1d(axes)
    any_plotted = False

    for ax, (metric_key, panel_title, y_label, as_percent) in zip(axes, metrics):
        scale = 100.0 if as_percent else 1.0
        band_labels: list[str] = []
        block_values: list[float] = []
        lovo_means: list[float] = []
        lovo_stds: list[float] = []
        for band in bands:
            block_row = block_rows.loc[block_rows["dataset"] == band]
            lovo_row = lovo_rows.loc[lovo_rows["dataset"] == band]
            if block_row.empty or lovo_row.empty:
                continue
            block_value = pd.to_numeric(
                pd.Series([block_row.iloc[0].get(metric_key)]),
                errors="coerce",
            ).iloc[0]
            lovo_mean = pd.to_numeric(
                pd.Series([lovo_row.iloc[0].get(f"{metric_key}_mean")]),
                errors="coerce",
            ).iloc[0]
            lovo_std = pd.to_numeric(
                pd.Series([lovo_row.iloc[0].get(f"{metric_key}_std")]),
                errors="coerce",
            ).iloc[0]
            if pd.isna(block_value) or pd.isna(lovo_mean):
                continue
            band_labels.append(band)
            block_values.append(float(block_value) * scale)
            lovo_means.append(float(lovo_mean) * scale)
            lovo_stds.append(0.0 if pd.isna(lovo_std) else float(lovo_std) * scale)

        if band_labels:
            x = np.arange(len(band_labels))
            width = 0.35
            ax.bar(x - width / 2, block_values, width, label="Temporal Block", color="#4c72b0")
            ax.bar(
                x + width / 2,
                lovo_means,
                width,
                yerr=lovo_stds,
                capsize=4,
                label="LOVO mean ± SD",
                color="#dd8452",
            )
            ax.set_xticks(x, band_labels)
            any_plotted = True
        else:
            ax.text(
                0.5,
                0.5,
                "Need both Block and LOVO results",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set_ylabel(y_label)
        ax.set_title(panel_title, fontsize=11.5)
        ax.grid(axis="y", alpha=0.3)

    if not any_plotted:
        plt.close(fig)
        print(f"Block vs LOVO metrics unavailable for {model}.")
        return

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save_and_show(fig, save_path, show=show)


def _block_vs_lovo_diff_records(
    block_predictions: pd.DataFrame,
    lovo_predictions: pd.DataFrame,
) -> tuple[list[dict], list[dict], list[dict], int, int] | None:
    """Return shared-position block/LOVO records plus their diff, in percentage points."""
    block_by_key = {
        (record["row_idx"], record["col_idx"]): record
        for record in _floor_plan_records(block_predictions)
    }
    lovo_by_key = {
        (record["row_idx"], record["col_idx"]): record
        for record in _floor_plan_records(lovo_predictions)
    }
    shared_keys = sorted(set(block_by_key) & set(lovo_by_key))
    if not shared_keys:
        return None

    diff_records = [
        {
            "row_idx": row_idx,
            "col_idx": col_idx,
            "accuracy_diff_pp": (
                block_by_key[row_idx, col_idx]["accuracy"]
                - lovo_by_key[row_idx, col_idx]["accuracy"]
            )
            * 100.0,
        }
        for row_idx, col_idx in shared_keys
    ]
    block_records = [block_by_key[key] for key in shared_keys]
    lovo_records = [lovo_by_key[key] for key in shared_keys]
    n_rows = len(FLOOR_PLAN_ROWS)
    n_cols = max(col_idx for _, col_idx in shared_keys) + 1
    return block_records, lovo_records, diff_records, n_rows, n_cols


def plot_block_vs_lovo_accuracy_diff(
    block_predictions: pd.DataFrame,
    lovo_predictions: pd.DataFrame,
    *,
    annotate: bool = True,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    r"""Plot :math:`\Delta A_p = A_{p,\mathrm{Block}} - A_{p,\mathrm{LOVO}}` on the floor plan.

    Intended for use alongside the standalone Block and LOVO floor-plan figures, so
    only the difference is drawn here rather than repeating both accuracy maps.
    """
    _validate_columns(block_predictions, {"true_location", "pred_location", "distance_error"})
    _validate_columns(lovo_predictions, {"true_location", "pred_location", "distance_error"})
    shared = _block_vs_lovo_diff_records(block_predictions, lovo_predictions)
    if shared is None:
        print("No shared floor-plan positions between block and LOVO predictions.")
        return
    _, _, diff_records, n_rows, n_cols = shared

    max_abs_diff_pp = max((abs(record["accuracy_diff_pp"]) for record in diff_records), default=0.0)
    limit = max(max_abs_diff_pp, 1e-6)
    norm = mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    fig = _render_floor_plan_panel(
        diff_records,
        metric_key="accuracy_diff_pp",
        cmap_name=FLOOR_PLAN_DIFF_CMAP,
        norm=norm,
        metric_label="Accuracy difference (percentage points)",
        fmt_fn=lambda value: f"{value:+.0f} pp",
        annotate=annotate,
        n_rows=n_rows,
        n_cols=n_cols,
    )
    _save_and_show(fig, save_path, show=show)


def plot_block_vs_lovo_floor_plan(
    block_predictions: pd.DataFrame,
    lovo_predictions: pd.DataFrame,
    *,
    title: str = "",
    annotate: bool = True,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Compare block and LOVO per-position accuracy and their difference on the floor plan.

    Kept as an alternative to :func:`plot_block_vs_lovo_accuracy_diff` for the case
    where the standalone Block/LOVO floor plans are not otherwise shown; that
    function should be preferred when they are, to avoid repeating both maps.
    """
    del title
    import matplotlib.patches as mpatches

    _validate_columns(block_predictions, {"true_location", "pred_location", "distance_error"})
    _validate_columns(lovo_predictions, {"true_location", "pred_location", "distance_error"})
    shared = _block_vs_lovo_diff_records(block_predictions, lovo_predictions)
    if shared is None:
        print("No shared floor-plan positions between block and LOVO predictions.")
        return
    block_records, lovo_records, diff_records, n_rows, n_cols = shared

    max_abs_diff_pp = max((abs(record["accuracy_diff_pp"]) for record in diff_records), default=0.0)
    diff_limit = max(max_abs_diff_pp, 1e-6)

    panels = [
        (
            block_records,
            "accuracy",
            FLOOR_PLAN_ACCURACY_CMAP,
            mcolors.Normalize(vmin=0.0, vmax=1.0),
            "Temporal Block accuracy",
            lambda value: f"{value:.0%}",
        ),
        (
            lovo_records,
            "accuracy",
            FLOOR_PLAN_ACCURACY_CMAP,
            mcolors.Normalize(vmin=0.0, vmax=1.0),
            "LOVO accuracy",
            lambda value: f"{value:.0%}",
        ),
        (
            diff_records,
            "accuracy_diff_pp",
            FLOOR_PLAN_DIFF_CMAP,
            mcolors.TwoSlopeNorm(vmin=-diff_limit, vcenter=0.0, vmax=diff_limit),
            "Accuracy difference (pp)",
            lambda value: f"{value:+.0f} pp",
        ),
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(max(19, n_cols * 1.1 * 3 + 3.5), max(5.5, n_rows * 1.25 + 1.2)),
    )
    for ax, (records, metric_key, cmap_name, norm, panel_label, fmt_fn) in zip(axes, panels):
        cmap = plt.colormaps[cmap_name]
        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        _draw_floor_background(ax, n_rows, n_cols, mpatches)
        _draw_floor_metric_cells(ax, records, metric_key, cmap, norm, annotate, fmt_fn, mpatches)
        ax.set_xticks(range(n_cols))
        ax.set_xticklabels([str(index + 1) for index in range(n_cols)], fontsize=9)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(list(FLOOR_PLAN_ROWS), fontsize=9)
        ax.set_xlabel("Floor-plan column", fontsize=10)
        ax.set_ylabel("Floor-plan row", fontsize=10)
        ax.set_title(panel_label, fontsize=12, pad=10)
        ax.set_aspect("equal")
        scalar_mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        scalar_mappable.set_array([])
        colorbar = fig.colorbar(scalar_mappable, ax=ax, shrink=0.8, pad=0.02)
        colorbar.ax.tick_params(labelsize=9)

    fig.subplots_adjust(wspace=0.35)
    _save_and_show(fig, save_path, show=show)


# ---------------------------------------------------------------------------
# DL (CNN) analysis figures. Each figure treats the training seed as an
# explicit resampling dimension: Block curves/points are seed means (+/- SD
# across seeds), and LOVO curves/points first average seeds within each
# held-out volunteer, then average volunteers with equal weight, so no
# volunteer's window count dominates the aggregate.
# ---------------------------------------------------------------------------


def plot_dl_cdf_comparison(  # ruff: ignore[PLR0913]
    predictions: pd.DataFrame,
    *,
    split: str,
    seeds: Sequence[int],
    band_order: Sequence[str] = BAND_ORDER,
    band_model: str = "CNN",
    room_model: str = "CNN_room",
    room_band: str = "Fusion",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot Band CNN CDFs by frequency band and Band CNN vs Room CNN CDFs.

    Panel (a) compares 2.4 GHz / 5 GHz / Fusion for the Band CNN; panel (b)
    compares Band CNN and Room CNN at Fusion. Every curve is the mean CDF
    across seeds with a light +/-1 SD band. For ``split="lovo"`` the SD instead
    reflects the spread between each volunteer's own seed-mean CDF, matching
    equal-volunteer-weighted LOVO evaluation.
    """
    _validate_columns(
        predictions,
        {"dataset", "model", "distance_error", "split_mode", "seed"},
    )
    split_predictions = predictions.loc[predictions["split_mode"].astype(str) == split]
    all_errors = _numeric_distance_errors(split_predictions)
    if split_predictions.empty or all_errors.empty:
        print(f"No {split} DL predictions available for the CDF comparison.")
        return

    has_folds = (
        split == "lovo"
        and "held_out_user" in split_predictions.columns
        and split_predictions["held_out_user"].notna().any()
    )
    x_max = float(all_errors.max()) * 1.02
    grid = np.linspace(0.0, x_max, 250)
    band_colors = _band_color_map(band_order)
    any_plotted = False

    def _curve_mean_std(curve_predictions: pd.DataFrame) -> tuple[np.ndarray, np.ndarray] | None:
        if curve_predictions.empty:
            return None
        if has_folds:
            volunteer_mean_cdfs = []
            for _, volunteer_group in curve_predictions.groupby("held_out_user", sort=True):
                errors_by_seed = {
                    seed: _numeric_distance_errors(
                        volunteer_group.loc[volunteer_group["seed"] == seed],
                    ).to_numpy(dtype=float)
                    for seed in seeds
                }
                volunteer_mean_cdf, _ = _fold_cdf_mean_std(errors_by_seed, grid)
                if volunteer_mean_cdf is not None:
                    volunteer_mean_cdfs.append(volunteer_mean_cdf)
            if not volunteer_mean_cdfs:
                return None
            stacked = np.vstack(volunteer_mean_cdfs)
            return stacked.mean(axis=0), stacked.std(axis=0)
        errors_by_seed = {
            seed: _numeric_distance_errors(
                curve_predictions.loc[curve_predictions["seed"] == seed],
            ).to_numpy(dtype=float)
            for seed in seeds
        }
        return _fold_cdf_mean_std(errors_by_seed, grid)

    def _draw_curve(ax: Axes, label: str, curve_predictions: pd.DataFrame, color: str) -> None:
        nonlocal any_plotted
        result = _curve_mean_std(curve_predictions)
        if result is None or result[0] is None:
            return
        mean_cdf, std_cdf = result
        ax.plot(grid, mean_cdf, linewidth=2, label=label, color=color)
        ax.fill_between(
            grid,
            np.clip(mean_cdf - std_cdf, 0.0, 1.0),
            np.clip(mean_cdf + std_cdf, 0.0, 1.0),
            color=color,
            alpha=0.18,
            linewidth=0,
        )
        any_plotted = True

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    for band in band_order:
        curve_predictions = split_predictions.loc[
            (split_predictions["model"] == band_model) & (split_predictions["dataset"] == band)
        ]
        _draw_curve(axes[0], band, curve_predictions, band_colors.get(band))

    band_cnn_predictions = split_predictions.loc[
        (split_predictions["model"] == band_model) & (split_predictions["dataset"] == room_band)
    ]
    room_cnn_predictions = split_predictions.loc[
        (split_predictions["model"] == room_model) & (split_predictions["dataset"] == room_band)
    ]
    _draw_curve(axes[1], "B-CNN", band_cnn_predictions, "#4c72b0")
    _draw_curve(axes[1], "R-CNN", room_cnn_predictions, "#dd8452")

    if not any_plotted:
        plt.close(fig)
        print(f"No {split} DL predictions available for the CDF comparison.")
        return

    axes[0].set_title("(a) B-CNN", fontsize=11)
    axes[1].set_title("(b) B-CNN vs R-CNN (Fusion)", fontsize=11)
    for ax in axes:
        ax.set_xlabel("Distance error (m)")
        ax.set_xlim(0, x_max)
        ax.grid(alpha=0.3)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles, labels, fontsize=9, loc="lower right")
    axes[0].set_ylabel("Cumulative probability")
    axes[0].set_ylim(0, 1.02)
    fig.tight_layout()
    _save_and_show(fig, save_path, show=show)


def _dl_volunteer_seed_means(
    curve_predictions: pd.DataFrame,
    seeds: Sequence[int],
    *,
    user_column: str = "held_out_user",
) -> dict[str, float]:
    """Return {user: seed-averaged position accuracy in %} for one DL curve."""
    result: dict[str, float] = {}
    for volunteer, volunteer_group in curve_predictions.groupby(user_column, sort=True):
        seed_accuracies = []
        for seed in seeds:
            seed_group = volunteer_group.loc[volunteer_group["seed"] == seed]
            if seed_group.empty:
                continue
            seed_accuracies.append(
                float((seed_group["true_position"] == seed_group["pred_position"]).mean()),
            )
        if seed_accuracies:
            result[str(volunteer)] = float(np.mean(seed_accuracies)) * 100.0
    return result


def _draw_dl_volunteer_panel(
    ax: Axes,
    x_labels: Sequence[str],
    data: dict[str, dict[str, float]],
    title: str,
    *,
    label_prefix: str = "Volunteer",
    show_legend: bool = True,
) -> bool:
    """Draw one per-user slope panel; return whether anything was plotted."""
    volunteers = sorted(
        {volunteer for values in data.values() for volunteer in values},
        key=str,
    )
    if not volunteers or not x_labels:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11)
        return False

    x_positions = np.arange(len(x_labels))
    value_grid = np.full((len(volunteers), len(x_labels)), np.nan)
    for volunteer_idx, volunteer in enumerate(volunteers):
        for label_idx, label in enumerate(x_labels):
            value_grid[volunteer_idx, label_idx] = data.get(label, {}).get(volunteer, np.nan)
        values = value_grid[volunteer_idx]
        valid = ~np.isnan(values)
        if not valid.any():
            continue
        ax.plot(
            x_positions[valid],
            values[valid],
            marker=VOLUNTEER_MARKERS[volunteer_idx % len(VOLUNTEER_MARKERS)],
            markersize=5.5,
            linewidth=1.0,
            alpha=0.55,
            color=VOLUNTEER_COLORS[volunteer_idx % len(VOLUNTEER_COLORS)],
            label=f"{label_prefix} {volunteer}",
        )

    means = np.nanmean(value_grid, axis=0)
    stds = np.nanstd(value_grid, axis=0, ddof=1) if len(volunteers) > 1 else np.zeros_like(means)
    ax.errorbar(
        x_positions,
        means,
        yerr=stds,
        marker="D",
        markersize=6,
        linewidth=1.8,
        color="black",
        alpha=0.85,
        capsize=3,
        label="Mean ± SD",
        zorder=5,
    )

    finite_values = value_grid[~np.isnan(value_grid)]
    y_upper = 25.0
    if finite_values.size:
        y_upper = max(25.0, float(np.ceil(finite_values.max() / 5.0) * 5.0))
    ax.set_ylim(0.0, y_upper)
    ax.set_yticks(np.arange(0.0, y_upper + 1.0, 5.0))
    ax.set_xticks(x_positions, x_labels)
    ax.set_xlim(-0.4, len(x_labels) - 0.6)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    if show_legend:
        ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    return True


def plot_dl_volunteer_variability(  # ruff: ignore[PLR0913]
    predictions: pd.DataFrame,
    *,
    seeds: Sequence[int],
    band_order: Sequence[str] = BAND_ORDER,
    band_model: str = "CNN",
    room_model: str = "CNN_room",
    room_band: str = "Fusion",
    split_mode: str = "lovo",
    user_column: str = "held_out_user",
    label_prefix: str = "Volunteer",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot each user's seed-averaged position accuracy for one DL split.

    Panel (a) compares bands for the Band CNN; panel (b) compares Band CNN and
    Room CNN at Fusion. Each point is one user's position accuracy averaged
    across the three seeds, connected across x-categories. Both panels share
    the same users, so a single legend below the figure stands in for the two
    identical per-panel legends. Defaults match the original LOVO use (one
    line per held-out volunteer fold); pass ``split_mode="cross_session"``,
    ``user_column="user"`` to reuse this for Cross Session's returning users
    instead.
    """
    _validate_columns(
        predictions,
        {"dataset", "model", "split_mode", user_column, "true_position", "pred_position", "seed"},
    )
    split_predictions = predictions.loc[predictions["split_mode"].astype(str) == split_mode]
    if split_predictions.empty:
        print(
            f"No {split_mode} DL predictions available for the {label_prefix.lower()}-variability plot.",
        )
        return

    panel_a_data = {
        band: _dl_volunteer_seed_means(
            split_predictions.loc[
                (split_predictions["model"] == band_model) & (split_predictions["dataset"] == band)
            ],
            seeds,
            user_column=user_column,
        )
        for band in band_order
    }
    panel_b_data = {
        "B-CNN": _dl_volunteer_seed_means(
            split_predictions.loc[
                (split_predictions["model"] == band_model)
                & (split_predictions["dataset"] == room_band)
            ],
            seeds,
            user_column=user_column,
        ),
        "R-CNN": _dl_volunteer_seed_means(
            split_predictions.loc[
                (split_predictions["model"] == room_model)
                & (split_predictions["dataset"] == room_band)
            ],
            seeds,
            user_column=user_column,
        ),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
    plotted_a = _draw_dl_volunteer_panel(
        axes[0],
        list(band_order),
        panel_a_data,
        "(a) B-CNN",
        label_prefix=label_prefix,
        show_legend=False,
    )
    plotted_b = _draw_dl_volunteer_panel(
        axes[1],
        ["B-CNN", "R-CNN"],
        panel_b_data,
        "(b) B-CNN vs R-CNN (Fusion)",
        label_prefix=label_prefix,
        show_legend=False,
    )
    if not (plotted_a or plotted_b):
        plt.close(fig)
        print(
            f"No {split_mode} fold metrics available for the {label_prefix.lower()}-variability plot.",
        )
        return

    axes[0].set_ylabel("Position accuracy (%)")
    legend_ax = axes[0] if plotted_a else axes[1]
    handles, labels_ = legend_ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels_,
        fontsize=8.5,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    _save_and_show(fig, save_path, show=show)


def plot_dl_block_vs_lovo_metrics(
    seed_summary: pd.DataFrame,
    *,
    band_order: Sequence[str] = BAND_ORDER,
    band_model: str = "CNN",
    room_model: str = "CNN_room",
    room_band: str = "Fusion",
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot Block vs LOVO position accuracy and mean localization error for four DL configs.

    Configs are the Band CNN at each band plus the Room CNN at Fusion. Bars use
    the seed means from :func:`~utils.DL.dl_pipeline.dl_seed_summary_table`,
    with SD-across-seeds error bars on both splits. No in-figure title is
    drawn; identify the figure in its caption instead.
    """
    configs = [(band_model, band, f"Band CNN\n{band}") for band in band_order]
    configs.append((room_model, room_band, f"Room CNN\n{room_band}"))
    metrics = (
        ("position_accuracy", "Position accuracy", "Position accuracy (%)", True),
        ("mean_distance_error", "Mean localization error", "Mean localization error (m)", False),
    )

    fig, axes = plt.subplots(1, len(metrics), figsize=(6.8 * len(metrics), 4.6))
    axes = np.atleast_1d(axes)
    any_plotted = False

    for ax, (metric_key, panel_title, y_label, as_percent) in zip(axes, metrics):
        scale = 100.0 if as_percent else 1.0
        labels: list[str] = []
        block_values: list[float] = []
        block_stds: list[float] = []
        lovo_values: list[float] = []
        lovo_stds: list[float] = []
        for model, band, label in configs:
            block_row = seed_summary.loc[
                (seed_summary["model"] == model)
                & (seed_summary["dataset"] == band)
                & (seed_summary["split"] == "block")
            ]
            lovo_row = seed_summary.loc[
                (seed_summary["model"] == model)
                & (seed_summary["dataset"] == band)
                & (seed_summary["split"] == "lovo")
            ]
            if block_row.empty or lovo_row.empty:
                continue
            block_mean = pd.to_numeric(
                pd.Series([block_row.iloc[0].get(f"{metric_key}_mean")]),
                errors="coerce",
            ).iloc[0]
            block_std = pd.to_numeric(
                pd.Series([block_row.iloc[0].get(f"{metric_key}_std")]),
                errors="coerce",
            ).iloc[0]
            lovo_mean = pd.to_numeric(
                pd.Series([lovo_row.iloc[0].get(f"{metric_key}_mean")]),
                errors="coerce",
            ).iloc[0]
            lovo_std = pd.to_numeric(
                pd.Series([lovo_row.iloc[0].get(f"{metric_key}_std")]),
                errors="coerce",
            ).iloc[0]
            if pd.isna(block_mean) or pd.isna(lovo_mean):
                continue
            labels.append(label)
            block_values.append(float(block_mean) * scale)
            block_stds.append(0.0 if pd.isna(block_std) else float(block_std) * scale)
            lovo_values.append(float(lovo_mean) * scale)
            lovo_stds.append(0.0 if pd.isna(lovo_std) else float(lovo_std) * scale)

        if labels:
            x = np.arange(len(labels))
            width = 0.35
            ax.bar(
                x - width / 2,
                block_values,
                width,
                yerr=block_stds,
                capsize=4,
                label="Temporal Block mean ± SD",
                color="#4c72b0",
            )
            ax.bar(
                x + width / 2,
                lovo_values,
                width,
                yerr=lovo_stds,
                capsize=4,
                label="LOVO mean ± SD",
                color="#dd8452",
            )
            ax.set_xticks(x, labels, fontsize=8.5)
            any_plotted = True
        else:
            ax.text(
                0.5,
                0.5,
                "Need both Block and LOVO results",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
        ax.set_ylabel(y_label)
        ax.set_title(panel_title, fontsize=11.5)
        ax.grid(axis="y", alpha=0.3)

    if not any_plotted:
        plt.close(fig)
        print("Block vs LOVO DL metrics unavailable.")
        return

    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save_and_show(fig, save_path, show=show)


def _dl_block_floor_plan_records(
    predictions: pd.DataFrame,
    seeds: Sequence[int],
) -> dict[tuple[int, int], dict]:
    """Average per-position Block accuracy across seeds, keyed by grid cell."""
    records: dict[tuple[int, int], dict] = {}
    for location, group in predictions.groupby("true_location"):
        match = LOCATION_PATTERN.fullmatch(_normalize_location_label(location))
        if match is None:
            continue
        row_letter = match.group("row")
        if row_letter not in FLOOR_PLAN_ROWS:
            continue
        seed_accuracies = []
        for seed in seeds:
            seed_group = group.loc[group["seed"] == seed]
            if seed_group.empty:
                continue
            seed_accuracies.append(
                float((seed_group["true_location"] == seed_group["pred_location"]).mean()),
            )
        if not seed_accuracies:
            continue
        key = (FLOOR_PLAN_ROWS.index(row_letter), int(match.group("column")) - 1)
        records[key] = {
            "row_idx": key[0],
            "col_idx": key[1],
            "accuracy": float(np.mean(seed_accuracies)),
        }
    return records


def _dl_lovo_floor_plan_records(
    predictions: pd.DataFrame,
    seeds: Sequence[int],
) -> dict[tuple[int, int], dict]:
    """Average per-position LOVO accuracy: seed-mean per volunteer, then equal volunteer mean."""
    records: dict[tuple[int, int], dict] = {}
    for location, group in predictions.groupby("true_location"):
        match = LOCATION_PATTERN.fullmatch(_normalize_location_label(location))
        if match is None:
            continue
        row_letter = match.group("row")
        if row_letter not in FLOOR_PLAN_ROWS:
            continue
        volunteer_means = []
        for _, volunteer_group in group.groupby("held_out_user", sort=True):
            seed_accuracies = []
            for seed in seeds:
                seed_group = volunteer_group.loc[volunteer_group["seed"] == seed]
                if seed_group.empty:
                    continue
                seed_accuracies.append(
                    float((seed_group["true_location"] == seed_group["pred_location"]).mean()),
                )
            if seed_accuracies:
                volunteer_means.append(float(np.mean(seed_accuracies)))
        if not volunteer_means:
            continue
        key = (FLOOR_PLAN_ROWS.index(row_letter), int(match.group("column")) - 1)
        records[key] = {
            "row_idx": key[0],
            "col_idx": key[1],
            "accuracy": float(np.mean(volunteer_means)),
        }
    return records


def plot_dl_spatial_generalization(
    block_predictions: pd.DataFrame,
    lovo_predictions: pd.DataFrame,
    *,
    seeds: Sequence[int],
    annotate: bool = True,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Save three floor-plan figures for the Band CNN (Fusion): Block accuracy,
    LOVO accuracy, and the accuracy decrease from Block to LOVO.

    Each is its own single-panel figure (rather than one wide three-panel
    figure) so cell values and axes stay legible at dissertation page width,
    matching :func:`plot_floor_plan_heatmap`. Block positions average accuracy
    across the three seeds; LOVO positions first average seeds within each
    held-out volunteer, then average volunteers with equal weight. The Block
    and LOVO maps share identical 0-1 colour limits. The decrease map plots
    Block-minus-LOVO accuracy, which is one-signed here (LOVO never
    outperforms Block at any position), so it uses a sequential red scale
    from 0 to the actual maximum decrease rather than a diverging scale that
    would waste half its range on unused negative values.
    """
    _validate_columns(block_predictions, {"true_location", "pred_location", "seed"})
    _validate_columns(lovo_predictions, {"true_location", "pred_location", "seed", "held_out_user"})

    block_by_key = _dl_block_floor_plan_records(block_predictions, seeds)
    lovo_by_key = _dl_lovo_floor_plan_records(lovo_predictions, seeds)
    shared_keys = sorted(set(block_by_key) & set(lovo_by_key))
    if not shared_keys:
        print("No shared floor-plan positions between block and LOVO DL predictions.")
        return

    block_records = [block_by_key[key] for key in shared_keys]
    lovo_records = [lovo_by_key[key] for key in shared_keys]
    decrease_records = [
        {
            "row_idx": row_idx,
            "col_idx": col_idx,
            "accuracy_decrease_pp": (
                block_by_key[row_idx, col_idx]["accuracy"]
                - lovo_by_key[row_idx, col_idx]["accuracy"]
            )
            * 100.0,
        }
        for row_idx, col_idx in shared_keys
    ]
    n_rows = len(FLOOR_PLAN_ROWS)
    n_cols = max(col_idx for _, col_idx in shared_keys) + 1
    # Use the true maximum so the colour bar always spans every plotted cell; a
    # rounded/percentile cap would visually clip outlier positions off the top.
    max_decrease_pp = max(
        (record["accuracy_decrease_pp"] for record in decrease_records),
        default=0.0,
    )
    decrease_vmax = max(max_decrease_pp, 1e-6)

    acc_norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    decrease_norm = mcolors.Normalize(vmin=0.0, vmax=decrease_vmax)

    panels = [
        (
            block_records,
            "accuracy",
            FLOOR_PLAN_ACCURACY_CMAP,
            acc_norm,
            "Position accuracy",
            lambda v: f"{v:.0%}",
            "block_accuracy",
        ),
        (
            lovo_records,
            "accuracy",
            FLOOR_PLAN_ACCURACY_CMAP,
            acc_norm,
            "Position accuracy",
            lambda v: f"{v:.0%}",
            "lovo_accuracy",
        ),
        (
            decrease_records,
            "accuracy_decrease_pp",
            FLOOR_PLAN_DECREASE_CMAP,
            decrease_norm,
            "Accuracy decrease (percentage points)",
            lambda v: f"{v:.0f} pp",
            "accuracy_decrease",
        ),
    ]
    for records, metric_key, cmap_name, norm, metric_label, fmt_fn, filename_suffix in panels:
        fig = _render_floor_plan_panel(
            records,
            metric_key=metric_key,
            cmap_name=cmap_name,
            norm=norm,
            metric_label=metric_label,
            fmt_fn=fmt_fn,
            annotate=annotate,
            n_rows=n_rows,
            n_cols=n_cols,
        )
        output = None
        if save_path is not None:
            base = Path(save_path)
            output = base.with_name(f"{base.stem}_{filename_suffix}.pdf")
        _save_and_show(fig, output, show=show)


def save_training_curves(history: pd.DataFrame, save_path: str | Path, title: str) -> None:
    """Save the CNN training and validation loss/accuracy curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[1].plot(history["epoch"], history["train_acc"], label="train")
    axes[1].plot(history["epoch"], history["val_acc"], label="val")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy")
    axes[1].legend()
    output = save_figure(fig, save_path, kind="vector")
    plt.close(fig)
    print(f"[plots] saved {output}.")


def set_all_subcarrier_ticks(ax: Axes, subcarrier_count: int) -> None:
    """Label every subcarrier index on an axis."""
    subcarrier_index = np.arange(subcarrier_count)
    ax.set_xticks(subcarrier_index)
    ax.set_xticklabels(subcarrier_index, rotation=90, fontsize=6)


def set_sparse_index_ticks(ax: Axes, values: np.ndarray, axis: str) -> None:
    """Add a small, evenly spaced set of index ticks to an axis."""
    if values.size == 0:
        return
    tick_count = min(8, values.size)
    tick_positions = np.unique(np.linspace(0, values.size - 1, tick_count, dtype=int))
    if axis == "x":
        ax.set_xticks(tick_positions)
        ax.set_xticklabels(values[tick_positions])
        return
    if axis == "y":
        ax.set_yticks(tick_positions)
        ax.set_yticklabels(values[tick_positions])
        return
    raise ValueError(INVALID_AXIS_MESSAGE)


def magnitude_to_db(magnitude: np.ndarray, epsilon: float = DB_EPSILON) -> np.ndarray:
    """Convert linear CSI magnitude to decibels with a numerical floor."""
    magnitude_array = np.asarray(magnitude, dtype=float)
    return 20.0 * np.log10(np.clip(magnitude_array, epsilon, None))


def select_aligned_magnitude_interval(  # ruff: ignore[PLR0913]
    magnitude_stages: CsiStageMaps,
    *,
    position: str,
    user: str,
    trial: str,
    anchor_pair: int,
    packet_count: int,
    packet_selection: str,
) -> SelectedMagnitudeStages:
    """Select one shared ordinal packet interval from three aligned CSI stages."""
    required_stages = ("raw", "calibrated", "normalized")
    missing_stages = [stage for stage in required_stages if stage not in magnitude_stages]
    if missing_stages:
        msg = f"Magnitude-stage data is missing: {', '.join(missing_stages)}."
        raise ValueError(msg)
    if packet_count <= 0:
        raise ValueError("packet_count must be greater than zero.")

    location_key = normalize_location_input(str(position))
    if location_key is None:
        raise ValueError(f"Invalid CSI position: {position!r}.")
    user_key = _indexed_recording_key(user, "user")
    trial_key = _indexed_recording_key(trial, "trial")
    low_esp_key, high_esp_key = _anchor_pair_keys(anchor_pair)
    esp_keys = (low_esp_key, high_esp_key)
    scenario_key = _unique_recording_scenario(
        magnitude_stages["calibrated"],
        location_key=location_key,
        user_key=user_key,
        trial_key=trial_key,
        esp_keys=esp_keys,
    )

    calibrated_pair = tuple(
        _recording_magnitude(
            magnitude_stages["calibrated"],
            scenario_key=scenario_key,
            location_key=location_key,
            user_key=user_key,
            esp_key=esp_key,
            trial_key=trial_key,
        )
        for esp_key in esp_keys
    )
    available_by_anchor = [magnitude.shape[0] for magnitude in calibrated_pair]
    common_packet_count = min(available_by_anchor)
    if common_packet_count < packet_count:
        msg = (
            f"Requested {packet_count} common valid packets, but only "
            f"{common_packet_count} are available for {low_esp_key} and {high_esp_key} "
            f"(counts: {available_by_anchor[0]} and {available_by_anchor[1]})."
        )
        raise ValueError(msg)
    start = _packet_interval_start(
        common_packet_count,
        packet_count=packet_count,
        method=packet_selection,
    )
    packet_slice = slice(start, start + packet_count)

    selected: SelectedMagnitudeStages = {}
    for stage_name in required_stages:
        stage_pair = []
        for esp_index, esp_key in enumerate(esp_keys):
            magnitude = _recording_magnitude(
                magnitude_stages[stage_name],
                scenario_key=scenario_key,
                location_key=location_key,
                user_key=user_key,
                esp_key=esp_key,
                trial_key=trial_key,
            )
            expected_shape = calibrated_pair[esp_index].shape
            if magnitude.shape != expected_shape:
                msg = (
                    f"Packet alignment failed for {stage_name}/{esp_key}: expected shape "
                    f"{expected_shape}, got {magnitude.shape}."
                )
                raise ValueError(msg)
            stage_pair.append(magnitude[packet_slice])
        selected[stage_name] = (stage_pair[0], stage_pair[1])
    return selected


def plot_csi_magnitude_stages(  # ruff: ignore[PLR0913]
    magnitude_stages: CsiStageMaps,
    *,
    position: str,
    user: str,
    trial: str,
    anchor_pair: int,
    packet_count: int,
    packet_selection: str,
    normalized_limit_percentile: float,
    surface_elevation: float,
    surface_azimuth: float,
    save: bool,
    output_directory: str | Path,
) -> None:
    """Plot paired heatmaps and 3D surfaces for raw, calibrated, and normalized CSI."""
    if not 0 < normalized_limit_percentile <= 100:
        raise ValueError("normalized_limit_percentile must be in (0, 100].")
    calibrated_magnitudes = magnitude_stages.get("calibrated")
    if calibrated_magnitudes is None:
        raise ValueError("Magnitude-stage data is missing the calibrated CSI map.")

    normalized_magnitudes, _ = process_magnitude_data(
        calibrated_magnitudes,
        normalization="empty_baseline",
        baseline_scope="per_session",
    )
    stages_with_normalized = {
        **magnitude_stages,
        "normalized": normalized_magnitudes,
    }
    selected = select_aligned_magnitude_interval(
        stages_with_normalized,
        position=position,
        user=user,
        trial=trial,
        anchor_pair=anchor_pair,
        packet_count=packet_count,
        packet_selection=packet_selection,
    )

    low_esp_key, high_esp_key = _anchor_pair_keys(anchor_pair)
    panel_titles = (
        f"(a) ESP {format_esp_key(low_esp_key)} — 2.4 GHz",
        f"(b) ESP {format_esp_key(high_esp_key)} — 5 GHz",
    )
    subtitle = (
        f"Position {format_location_key(normalize_location_input(str(position)) or '')} · "
        f"User {_display_recording_id(user)} · Trial {_display_recording_id(trial)} · "
        f"{packet_count} packets"
    )
    stage_settings = (
        ("raw", "Raw CSI magnitude", "csi_raw", "CSI magnitude (dB)", True),
        (
            "calibrated",
            "RSSI-calibrated CSI magnitude",
            "csi_calibrated",
            "CSI magnitude (dB)",
            True,
        ),
        (
            "normalized",
            "Empty-room-normalized CSI",
            "csi_normalized",
            "Normalized CSI value",
            False,
        ),
    )
    for stage_name, figure_title, filename_stem, value_label, convert_to_db in stage_settings:
        values = selected[stage_name]
        plot_values = (
            (magnitude_to_db(values[0]), magnitude_to_db(values[1])) if convert_to_db else values
        )
        cmap, norm = _magnitude_color_mapping(
            plot_values,
            normalized=not convert_to_db,
            normalized_limit_percentile=normalized_limit_percentile,
        )
        heatmap_figure = _plot_magnitude_heatmap_pair(
            plot_values,
            panel_titles=panel_titles,
            figure_title=figure_title,
            subtitle=subtitle,
            value_label=value_label,
            cmap=cmap,
            norm=norm,
        )
        _finish_magnitude_figure(
            heatmap_figure,
            save=save,
            output_directory=output_directory,
            filename=f"{filename_stem}_heatmap.pdf",
        )
        surface_figure = _plot_magnitude_surface_pair(
            plot_values,
            panel_titles=panel_titles,
            figure_title=figure_title,
            subtitle=subtitle,
            value_label=value_label,
            cmap=cmap,
            norm=norm,
            elevation=surface_elevation,
            azimuth=surface_azimuth,
        )
        _finish_magnitude_figure(
            surface_figure,
            save=save,
            output_directory=output_directory,
            filename=f"{filename_stem}_3d.pdf",
        )


def _indexed_recording_key(value: object, prefix: str) -> str:
    normalized = str(value).strip().lower().removeprefix(f"{prefix}_")
    if not normalized.isdigit():
        raise ValueError(f"Invalid {prefix} identifier: {value!r}.")
    return f"{prefix}_{int(normalized):02d}"


def _display_recording_id(value: object) -> str:
    normalized = str(value).strip().rsplit("_", maxsplit=1)[-1]
    return f"{int(normalized):02d}" if normalized.isdigit() else normalized


def _anchor_pair_keys(anchor_pair: int) -> tuple[str, str]:
    try:
        anchor_id = int(anchor_pair)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid anchor pair: {anchor_pair!r}.") from error
    if not 1 <= anchor_id <= 10:
        raise ValueError("anchor_pair must identify a 2.4 GHz ESP from 1 through 10.")
    return f"esp_{anchor_id:02d}", f"esp_{anchor_id + HIGH_FREQUENCY_ESP_OFFSET:02d}"


def _unique_recording_scenario(
    magnitudes: CsiMap,
    *,
    location_key: str,
    user_key: str,
    trial_key: str,
    esp_keys: tuple[str, str],
) -> str:
    matching_scenarios = []
    for scenario_key, locations_map in magnitudes.items():
        esps_map = locations_map.get(location_key, {}).get(user_key, {})
        if all(trial_key in esps_map.get(esp_key, {}) for esp_key in esp_keys):
            matching_scenarios.append(scenario_key)
    if not matching_scenarios:
        identity = f"{location_key}/{user_key}/{trial_key}/{esp_keys[0]}+{esp_keys[1]}"
        raise ValueError(f"No paired CSI recording was found for {identity}.")
    if len(matching_scenarios) > 1:
        msg = (
            f"The selected recording exists in multiple scenarios: {', '.join(matching_scenarios)}."
        )
        raise ValueError(msg)
    return matching_scenarios[0]


def _recording_magnitude(
    magnitudes: CsiMap,
    *,
    scenario_key: str,
    location_key: str,
    user_key: str,
    esp_key: str,
    trial_key: str,
) -> np.ndarray:
    try:
        magnitude = magnitudes[scenario_key][location_key][user_key][esp_key][trial_key]
    except KeyError as error:
        identity = f"{scenario_key}/{location_key}/{user_key}/{esp_key}/{trial_key}"
        raise ValueError(f"CSI recording stage is missing for {identity}.") from error
    magnitude_array = np.asarray(magnitude)
    if magnitude_array.ndim != MAGNITUDE_DIMS:
        raise ValueError(f"CSI magnitude for {esp_key} must be a 2D array.")
    return magnitude_array


def _packet_interval_start(available: int, *, packet_count: int, method: str) -> int:
    method_key = str(method).strip().lower()
    if method_key == "start":
        return 0
    if method_key == "middle":
        return (available - packet_count) // 2
    if method_key == "end":
        return available - packet_count
    raise ValueError("packet_selection must be 'start', 'middle', or 'end'.")


def _magnitude_color_mapping(
    values: tuple[np.ndarray, np.ndarray],
    *,
    normalized: bool,
    normalized_limit_percentile: float,
) -> tuple[mcolors.Colormap, mcolors.Normalize]:
    finite_values = np.concatenate([value[np.isfinite(value)] for value in values])
    if finite_values.size == 0:
        raise ValueError("The selected CSI interval contains no finite values to plot.")
    if normalized:
        absolute_values = np.abs(finite_values)
        limit = float(np.percentile(absolute_values, normalized_limit_percentile))
        if not np.isfinite(limit) or limit <= 0:
            limit = float(np.max(absolute_values))
        if not np.isfinite(limit) or limit <= 0:
            limit = float(np.finfo(float).eps)
        colors = plt.get_cmap("coolwarm")(np.linspace(0.0, 1.0, 257))
        colors[128] = (1.0, 1.0, 1.0, 1.0)
        cmap = mcolors.ListedColormap(colors, name="coolwarm_zero_white")
        return cmap, mcolors.TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    lower = float(np.min(finite_values))
    upper = float(np.max(finite_values))
    if lower == upper:
        padding = max(abs(lower), 1.0) * 1e-6
        lower -= padding
        upper += padding
    return plt.get_cmap("viridis"), mcolors.Normalize(vmin=lower, vmax=upper)


def _plot_magnitude_heatmap_pair(  # ruff: ignore[PLR0913]
    values: tuple[np.ndarray, np.ndarray],
    *,
    panel_titles: tuple[str, str],
    figure_title: str,
    subtitle: str,
    value_label: str,
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), constrained_layout=True)
    images = []
    for ax, panel_values, panel_title in zip(axes, values, panel_titles):
        packet_total, subcarrier_total = panel_values.shape
        image = ax.imshow(
            panel_values.T,
            origin="lower",
            aspect="auto",
            interpolation="none",
            cmap=cmap,
            norm=norm,
            extent=(0.5, packet_total + 0.5, -0.5, subcarrier_total - 0.5),
        )
        images.append(image)
        ax.set_title(panel_title, fontsize=11, pad=8)
        ax.set_xlabel("Packet index within window")
        ax.set_ylabel("Retained subcarrier index")
        _set_magnitude_axis_ticks(ax, packet_total, subcarrier_total)
        _style_magnitude_axis(ax)
    fig.colorbar(images[0], ax=axes, label=value_label, shrink=0.86, pad=0.025)
    fig.suptitle(f"{figure_title}\n{subtitle}", fontsize=14, linespacing=1.45)
    fig.patch.set_facecolor("white")
    return fig


def _plot_magnitude_surface_pair(  # ruff: ignore[PLR0913]
    values: tuple[np.ndarray, np.ndarray],
    *,
    panel_titles: tuple[str, str],
    figure_title: str,
    subtitle: str,
    value_label: str,
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
    elevation: float,
    azimuth: float,
):
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14.0, 6.2),
        constrained_layout=True,
        subplot_kw={"projection": "3d"},
    )
    surfaces = []
    for ax, panel_values, panel_title in zip(axes, values, panel_titles):
        packet_total, subcarrier_total = panel_values.shape
        packet_index, subcarrier_index = np.meshgrid(
            np.arange(1, packet_total + 1),
            np.arange(subcarrier_total),
        )
        surface = ax.plot_surface(
            packet_index,
            subcarrier_index,
            panel_values.T,
            rstride=1,
            cstride=1,
            linewidth=0,
            cmap=cmap,
            norm=norm,
            antialiased=True,
        )
        surfaces.append(surface)
        ax.set_title(panel_title, fontsize=11, pad=8)
        ax.set_xlabel("Packet index within window", labelpad=8)
        ax.set_ylabel("Retained subcarrier index", labelpad=8)
        ax.set_zlabel(value_label, labelpad=8)
        ax.set_zlim(norm.vmin, norm.vmax)
        ax.view_init(elev=elevation, azim=azimuth)
        _set_magnitude_axis_ticks(ax, packet_total, subcarrier_total)
        _style_magnitude_axis(ax, is_3d=True)
    fig.colorbar(surfaces[0], ax=axes, label=value_label, shrink=0.68, pad=0.035)
    fig.suptitle(f"{figure_title}\n{subtitle}", fontsize=14, linespacing=1.45)
    fig.patch.set_facecolor("white")
    return fig


def _set_magnitude_axis_ticks(ax: Axes, packet_total: int, subcarrier_total: int) -> None:
    x_ticks = np.unique(np.linspace(1, packet_total, min(7, packet_total), dtype=int))
    y_ticks = np.unique(np.linspace(0, subcarrier_total - 1, min(8, subcarrier_total), dtype=int))
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)


def _style_magnitude_axis(ax: Axes, *, is_3d: bool = False) -> None:
    ax.set_facecolor("white")
    ax.tick_params(colors="#262626", labelsize=8)
    ax.xaxis.label.set_color("#262626")
    ax.yaxis.label.set_color("#262626")
    if is_3d:
        ax.zaxis.label.set_color("#262626")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
            axis.pane.set_edgecolor("#d9d9d9")
            axis._axinfo["grid"]["color"] = (0.82, 0.82, 0.82, 0.55)  # ruff: ignore[SLF001]
        return
    ax.grid(color="#d0d0d0", linewidth=0.45, alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8a8a8a")
    ax.spines["bottom"].set_color("#8a8a8a")


def _finish_magnitude_figure(
    fig,
    *,
    save: bool,
    output_directory: str | Path,
    filename: str,
) -> None:
    if save:
        output_path = Path(output_directory) / filename
        output_path = save_figure(fig, output_path, kind="vector")
        print(f"[plots] saved {output_path}.")
    plt.show()


def visualization_magnitude_db(
    magnitude: np.ndarray,
    min_db: float = VISUALIZATION_MIN_DB,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert magnitude to dB and retain packets above the display threshold."""
    magnitude_db = magnitude_to_db(magnitude)
    if magnitude_db.ndim != MAGNITUDE_DIMS or magnitude_db.size == 0:
        return magnitude_db, np.empty(0, dtype=int)
    visible_sample_mask = np.all(magnitude_db >= min_db, axis=1)
    return magnitude_db[visible_sample_mask], np.flatnonzero(visible_sample_mask)


def plot_no_visible_magnitude_data(
    ax: Axes,
    label: str,
    min_db: float = VISUALIZATION_MIN_DB,
) -> None:
    """Render a labelled placeholder when a magnitude plot has no valid values."""
    ax.set_title(f"{label} | no samples >= {min_db:g} dB")
    ax.text(
        0.5,
        0.5,
        f"No samples >= {min_db:g} dB",
        ha="center",
        va="center",
        transform=ax.transAxes,
    )
    ax.set_axis_off()


def plot_blank_magnitude_slot(ax: Axes) -> None:
    """Hide an unused magnitude subplot."""
    ax.set_axis_off()


def normalize_location_input(value: str) -> str | None:
    """Normalize interactive location input to a nested-map key."""
    normalized_value = value.strip().replace(" ", "").upper()
    normalized_value = normalized_value.removeprefix("LOCATION_")
    match = CSI_LOCATION_PATTERN.fullmatch(normalized_value)
    if match is None:
        return None
    if normalized_value.replace("-", "") == "Z0":
        return EMPTY_ROOM_LOCATION_KEY
    return f"location_{match.group('letter')}-{match.group('number')}"


def normalize_esp_input(value: str) -> str | None:
    """Normalize interactive ESP input to a nested-map key."""
    normalized_value = value.strip().lower().removeprefix("esp_")
    if not normalized_value.isdigit():
        return None
    return f"esp_{int(normalized_value):02d}"


def format_location_key(location_key: str) -> str:
    """Format a location map key for display."""
    return location_key.removeprefix("location_")


def format_esp_key(esp_key: str) -> str:
    """Format an ESP map key for display."""
    return esp_key.removeprefix("esp_")


def sorted_location_keys(location_keys: set[str]) -> list[str]:
    """Sort nested-map location keys in physical grid order."""

    def sort_key(location_key: str) -> tuple[str, int]:
        """Return the row and numeric column used for location ordering."""
        location = format_location_key(location_key)
        if location == "Z-0":
            return "Z", 0
        letter, number = location.split("-", maxsplit=1)
        return letter, int(number)

    return sorted(location_keys, key=sort_key)


def sorted_esp_keys(esp_keys: set[str]) -> list[str]:
    """Sort ESP keys by their numeric identifier."""
    return sorted(esp_keys, key=lambda esp_key: int(format_esp_key(esp_key)))


def paired_esp_keys(esp_keys: list[str]) -> list[str]:
    """Order 2.4 GHz and 5 GHz ESP anchors in corresponding pairs."""
    esp_by_id: dict[int, str] = {}
    unordered_esp_keys = []
    for esp_key in esp_keys:
        try:
            esp_id = int(format_esp_key(esp_key))
        except ValueError:
            unordered_esp_keys.append(esp_key)
            continue
        esp_by_id[esp_id] = esp_key

    ordered_esp_keys = []
    used_ids: set[int] = set()
    for low_esp_id in LOW_FREQUENCY_ESP_IDS:
        high_esp_id = low_esp_id + HIGH_FREQUENCY_ESP_OFFSET
        for esp_id in (low_esp_id, high_esp_id):
            if esp_id in esp_by_id:
                ordered_esp_keys.append(esp_by_id[esp_id])
                used_ids.add(esp_id)
    ordered_esp_keys.extend(esp_by_id[esp_id] for esp_id in sorted(set(esp_by_id) - used_ids))
    ordered_esp_keys.extend(unordered_esp_keys)
    return ordered_esp_keys


def get_available_location_keys(magnitudes: CsiMap) -> list[str]:
    """Return locations that contain at least one magnitude recording."""
    return sorted_location_keys(
        {location_key for locations_map in magnitudes.values() for location_key in locations_map},
    )


def get_available_esp_keys_for_location(magnitudes: CsiMap, location_key: str) -> list[str]:
    """Return ESP keys with data for a selected location."""
    esp_keys: set[str] = set()
    for locations_map in magnitudes.values():
        users_map = locations_map.get(location_key)
        if users_map is None:
            continue
        for esps_map in users_map.values():
            esp_keys.update(esps_map)
    return sorted_esp_keys(esp_keys)


def prompt_yes_no(prompt: str) -> bool:
    """Prompt interactively until the user supplies a yes-or-no answer."""
    while True:
        answer = input(prompt).strip().lower()
        if answer in {"y", "yes", "s", "sim"}:
            return True
        if answer in {"n", "no", "nao", "não"}:
            return False
        print("Please answer yes or no.")


def prompt_location_key(magnitudes: CsiMap) -> str | None:
    """Prompt for one available location, allowing cancellation."""
    available_locations = get_available_location_keys(magnitudes)
    if not available_locations:
        print("No locations are available in magnitude_data.")
        return None
    location_text = ", ".join(
        format_location_key(location_key) for location_key in available_locations
    )
    print(f"Available locations: {location_text}")
    while True:
        answer = input("Which position/location do you want to analyse? ").strip()
        location_key = normalize_location_input(answer)
        if location_key in available_locations:
            return location_key
        print("Invalid location. Use one of the available locations, e.g. A1 or A-1.")


def prompt_esp_keys(magnitudes: CsiMap, location_key: str) -> list[str]:
    """Prompt for one or more ESPs available at a location."""
    available_esps = get_available_esp_keys_for_location(magnitudes, location_key)
    if not available_esps:
        print(f"No ESPs are available for {format_location_key(location_key)}.")
        return []
    esp_text = ", ".join(format_esp_key(esp_key) for esp_key in available_esps)
    print(f"Available ESPs for {format_location_key(location_key)}: {esp_text}")
    print("Type ESP IDs separated by spaces or commas, or type all.")
    while True:
        answer = input("Which ESPs do you want to analyse? ").strip()
        if answer.lower() == "all":
            return paired_esp_keys(available_esps)
        esp_keys = [
            esp_key
            for raw_esp in re.split(r"[\s,;]+", answer)
            if raw_esp
            for esp_key in [normalize_esp_input(raw_esp)]
            if esp_key is not None
        ]
        invalid_esps = [esp_key for esp_key in esp_keys if esp_key not in available_esps]
        if esp_keys and not invalid_esps:
            return list(dict.fromkeys(esp_keys))
        print("Invalid ESP selection. Use available ESP IDs, e.g. 08 18 or all.")


def iter_selected_magnitude_groups(
    magnitudes: CsiMap,
    location_key: str,
    esp_keys: list[str],
) -> Iterator[SelectedTrialGroup]:
    """Yield matching magnitude recordings for selected locations and ESPs."""
    for scenario_key, locations_map in magnitudes.items():
        users_map = locations_map.get(location_key)
        if users_map is None:
            continue
        for user_key, esps_map in users_map.items():
            trial_keys = sorted(
                {trial_key for esp_key in esp_keys for trial_key in esps_map.get(esp_key, {})},
            )
            for trial_key in trial_keys:
                entries: list[SelectedEntry] = []
                has_visible_entry = False
                for esp_key in esp_keys:
                    if trial_key not in esps_map.get(esp_key, {}):
                        entries.append((esp_key, None))
                        continue
                    magnitude = np.asarray(esps_map[esp_key][trial_key])
                    if magnitude.size == 0:
                        entries.append((esp_key, None))
                        continue
                    has_visible_entry = True
                    entries.append((esp_key, magnitude))
                if has_visible_entry:
                    yield scenario_key, location_key, user_key, trial_key, entries


def make_subplot_grid(entry_count: int, column_count: int) -> tuple[int, int]:
    """Return a compact row/column layout for a number of plots."""
    row_count = max(1, (entry_count + column_count - 1) // column_count)
    return row_count, column_count


def hide_unused_axes(axes: np.ndarray, used_count: int) -> None:
    """Hide subplot axes that were not populated."""
    for ax in axes.ravel()[used_count:]:
        ax.set_visible(False)


def plot_selected_magnitude_profiles(
    magnitudes: CsiMap,
    location_key: str,
    esp_keys: list[str],
    column_count: int = 2,
) -> None:
    """Plot packet-averaged magnitude profiles for selected recordings."""
    plot_count = 0
    # Keep each recording group in its own figure so trial and user identity stay
    # visible while ESP profiles are compared.
    for scenario_key, _, user_key, trial_key, entries in iter_selected_magnitude_groups(
        magnitudes,
        location_key,
        esp_keys,
    ):
        row_count, column_count = make_subplot_grid(len(entries), column_count)
        fig, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(9 * column_count, max(4.5, 4.2 * row_count)),
            constrained_layout=True,
            squeeze=False,
        )
        title = f"{scenario_key} / {location_key} / {user_key} / {trial_key}"
        for ax, (esp_key, magnitude) in zip(axes.ravel(), entries):
            if magnitude is None:
                plot_blank_magnitude_slot(ax)
                continue
            magnitude_db, _ = visualization_magnitude_db(magnitude)
            if magnitude_db.size == 0:
                plot_no_visible_magnitude_data(ax, esp_key)
                continue
            subcarrier_index = np.arange(magnitude.shape[1])
            ax.plot(
                subcarrier_index,
                magnitude_db.T,
                color="tab:blue",
                alpha=0.035,
                linewidth=0.45,
            )
            ax.plot(
                subcarrier_index,
                magnitude_db.mean(axis=0),
                color="black",
                linewidth=3.0,
                label="Mean",
            )
            ax.set_title(f"{esp_key} | {magnitude_db.shape[0]}/{magnitude.shape[0]} packets shown")
            ax.set_xlabel("Subcarrier index")
            ax.set_ylabel("CSI magnitude (dB)")
            set_all_subcarrier_ticks(ax, magnitude.shape[1])
            ax.grid(alpha=0.25)
            ax.legend()
        hide_unused_axes(axes, len(entries))
        fig.suptitle(f"CSI magnitude (dB) vs subcarrier | {title}")
        plt.show()
        plot_count += 1
    if plot_count == 0:
        print("No magnitude data found for the selected location/ESPs.")


def plot_selected_magnitude_heatmaps(  # ruff: ignore[PLR0913]
    magnitudes: CsiMap,
    location_key: str,
    esp_keys: list[str],
    packet_stride: int = 1,
    subcarrier_stride: int = 1,
    column_count: int = 2,
) -> None:
    """Plot packet-by-subcarrier magnitude heatmaps for selected recordings."""
    if packet_stride < 1 or subcarrier_stride < 1:
        raise ValueError(INVALID_STRIDE_MESSAGE)
    plot_count = 0
    for scenario_key, _, user_key, trial_key, entries in iter_selected_magnitude_groups(
        magnitudes,
        location_key,
        esp_keys,
    ):
        row_count, column_count = make_subplot_grid(len(entries), column_count)
        fig, axes = plt.subplots(
            row_count,
            column_count,
            figsize=(9 * column_count, max(4.8, 4.5 * row_count)),
            constrained_layout=True,
            squeeze=False,
        )
        title = f"{scenario_key} / {location_key} / {user_key} / {trial_key}"
        for ax, (esp_key, magnitude) in zip(axes.ravel(), entries):
            if magnitude is None:
                plot_blank_magnitude_slot(ax)
                continue
            magnitude_db, packet_index = visualization_magnitude_db(magnitude)
            if magnitude_db.size == 0:
                plot_no_visible_magnitude_data(ax, esp_key)
                continue
            magnitude_plot = magnitude_db[::packet_stride, ::subcarrier_stride]
            packet_index = packet_index[::packet_stride]
            subcarrier_index = np.arange(magnitude.shape[1])[::subcarrier_stride]
            image = ax.imshow(magnitude_plot, aspect="auto", origin="lower", cmap="viridis")
            ax.set_title(f"{esp_key} | {magnitude_db.shape[0]}/{magnitude.shape[0]} packets shown")
            ax.set_xlabel("Subcarrier index")
            ax.set_ylabel("Packet number")
            set_sparse_index_ticks(ax, subcarrier_index, "x")
            set_sparse_index_ticks(ax, packet_index, "y")
            fig.colorbar(image, ax=ax, shrink=0.82, label="CSI magnitude (dB)")
        hide_unused_axes(axes, len(entries))
        fig.suptitle(f"CSI magnitude (dB) heatmap | {title}")
        plt.show()
        plot_count += 1
    if plot_count == 0:
        print("No magnitude data found for the selected location/ESPs.")


def stack_same_width_profiles(profiles: list[np.ndarray]) -> np.ndarray:
    """Stack profiles with the most common subcarrier width."""
    if not profiles:
        return np.empty((0, 0), dtype=float)
    width_counts: dict[int, int] = {}
    for profile in profiles:
        width_counts[profile.shape[0]] = width_counts.get(profile.shape[0], 0) + 1
    target_width = max(width_counts, key=width_counts.get)
    return np.vstack([profile for profile in profiles if profile.shape[0] == target_width])


def collect_user_mean_profiles_db(
    magnitudes: CsiMap,
    scenario_key: str,
    location_key: str,
    esp_key: str,
) -> dict[str, np.ndarray]:
    """Collect each user's mean dB profile for one location and ESP."""
    users_map = magnitudes.get(scenario_key, {}).get(location_key, {})
    user_profiles: dict[str, np.ndarray] = {}
    for user_key, esps_map in users_map.items():
        trial_profiles = []
        for magnitude in esps_map.get(esp_key, {}).values():
            magnitude_array = np.asarray(magnitude)
            if (
                magnitude_array.ndim != MAGNITUDE_DIMS
                or magnitude_array.size == 0
                or magnitude_array.shape[0] == 0
            ):
                continue
            magnitude_db, _ = visualization_magnitude_db(magnitude_array)
            if magnitude_db.size:
                trial_profiles.append(magnitude_db.mean(axis=0))
        stacked_trials = stack_same_width_profiles(trial_profiles)
        if stacked_trials.size:
            user_profiles[user_key] = stacked_trials.mean(axis=0)
    return user_profiles


def empty_room_mean_profile_db(
    magnitudes: CsiMap,
    scenario_key: str,
    esp_key: str,
    target_shape: tuple[int, ...],
    empty_room_location_key: str = EMPTY_ROOM_LOCATION_KEY,
) -> np.ndarray | None:
    """Return the aggregate empty-room dB profile for one ESP when available."""
    empty_user_profiles = collect_user_mean_profiles_db(
        magnitudes,
        scenario_key,
        empty_room_location_key,
        esp_key,
    )
    matching_profiles = [
        profile for profile in empty_user_profiles.values() if profile.shape == target_shape
    ]
    if not matching_profiles:
        return None
    return np.vstack(matching_profiles).mean(axis=0)


def plot_average_magnitude_profiles_across_users(
    magnitudes: CsiMap,
    location_key: str,
    esp_keys: list[str],
    empty_room_location_key: str = EMPTY_ROOM_LOCATION_KEY,
    column_count: int = 2,
) -> None:
    """Compare average user profiles and optional empty-room baselines by ESP."""
    plot_count = 0
    for scenario_key in sorted(magnitudes):
        entries = []
        has_average_entry = False
        for esp_key in esp_keys:
            user_profiles = collect_user_mean_profiles_db(
                magnitudes,
                scenario_key,
                location_key,
                esp_key,
            )
            stacked_users = stack_same_width_profiles(list(user_profiles.values()))
            if stacked_users.size == 0:
                entries.append((esp_key, None, None, None, None))
                continue
            mean_profile = stacked_users.mean(axis=0)
            std_profile = stacked_users.std(axis=0)
            # Resolve an empty-room reference only after the occupied profiles
            # establish the compatible subcarrier shape.
            empty_profile = empty_room_mean_profile_db(
                magnitudes,
                scenario_key,
                esp_key,
                mean_profile.shape,
                empty_room_location_key=empty_room_location_key,
            )
            entries.append(
                (esp_key, stacked_users.shape[0], mean_profile, std_profile, empty_profile),
            )
            has_average_entry = True
        if not has_average_entry:
            continue

        row_count, grid_column_count = make_subplot_grid(len(entries), column_count)
        fig, axes = plt.subplots(
            row_count,
            grid_column_count,
            figsize=(9 * grid_column_count, max(4.6, 4.2 * row_count)),
            constrained_layout=True,
            squeeze=False,
        )
        for ax, (esp_key, user_count, mean_profile, std_profile, empty_profile) in zip(
            axes.ravel(),
            entries,
        ):
            if mean_profile is None or std_profile is None:
                plot_blank_magnitude_slot(ax)
                continue
            subcarrier_index = np.arange(mean_profile.shape[0])
            ax.plot(
                subcarrier_index,
                mean_profile,
                color="black",
                linewidth=2.5,
                label="Mean across users",
            )
            ax.fill_between(
                subcarrier_index,
                mean_profile - std_profile,
                mean_profile + std_profile,
                color="tab:blue",
                alpha=0.22,
                label="+/-1 sigma across users",
            )
            if empty_profile is not None:
                ax.plot(
                    subcarrier_index,
                    empty_profile,
                    color="tab:red",
                    linestyle="--",
                    linewidth=2.0,
                    label="Empty-room mean",
                )
            ax.set_title(f"{esp_key} | {user_count} users")
            ax.set_xlabel("Subcarrier index")
            ax.set_ylabel("CSI magnitude (dB)")
            set_all_subcarrier_ticks(ax, mean_profile.shape[0])
            ax.grid(alpha=0.25)
            ax.legend()
        hide_unused_axes(axes, len(entries))
        fig.suptitle(
            f"Average CSI magnitude (dB) across users | {scenario_key} / {location_key}",
        )
        plt.show()
        plot_count += 1
    if plot_count == 0:
        print("No user-average magnitude profiles found for the selected location/ESPs.")


def plot_magnitude_analysis_interactive(
    magnitudes: CsiMap,
    packet_stride_3d: int = 1,
    subcarrier_stride_3d: int = 1,
    empty_room_location_key: str = EMPTY_ROOM_LOCATION_KEY,
    column_count: int = 2,
) -> None:
    """Interactively select and display raw or normalized CSI magnitude data."""
    if not prompt_yes_no("Do you want to show graphs? [yes/no] "):
        print("Skipping graphs.")
        return
    location_key = prompt_location_key(magnitudes)
    if location_key is None:
        return
    esp_keys = prompt_esp_keys(magnitudes, location_key)
    if not esp_keys:
        return
    plot_selected_magnitude_profiles(
        magnitudes,
        location_key,
        esp_keys,
        column_count=column_count,
    )
    plot_selected_magnitude_heatmaps(
        magnitudes,
        location_key,
        esp_keys,
        packet_stride=packet_stride_3d,
        subcarrier_stride=subcarrier_stride_3d,
        column_count=column_count,
    )
    plot_average_magnitude_profiles_across_users(
        magnitudes,
        location_key,
        esp_keys,
        empty_room_location_key=empty_room_location_key,
        column_count=column_count,
    )


def plot_fingerprint_facets(  # noqa: PLR0913
    fingerprints: dict[str, pd.DataFrame],
    *,
    feature_family: str,
    esps: str | Sequence[str] = "all",
    share_y: bool = True,
    spreads: dict[str, pd.DataFrame] | None = None,
    marked_subcarriers: dict[str, Sequence[int]] | None = None,
    styles: dict[str, dict[str, object]] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot one or more organized fingerprints with one panel per ESP.

    ``styles`` maps a legend label to extra ``Axes.plot`` keyword arguments (e.g. the
    output of ``user_trial_styles``: colour per user, line style per trial).

    ``fingerprints`` maps a legend label to a table from ``organize_fingerprint``. Each ESP
    keeps its own retained-subcarrier axis; ``share_y`` compares absolute values across
    panels without rescaling them. ``spreads`` (same keys, SD tables) adds a shaded
    mean +/- SD band. ``marked_subcarriers`` maps an ESP to 1-based subcarrier numbers
    drawn as dotted vertical lines (e.g. pilot tones).
    """
    family = canonical_feature_family(feature_family)
    selected_esps = resolve_esps(next(iter(fingerprints.values())), esps)
    ncols = min(3, len(selected_esps))
    nrows = -(-len(selected_esps) // ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.2 * ncols, 3.3 * nrows),
        sharey=share_y,
        squeeze=False,
        layout="constrained",
    )

    for ax, esp in zip(axes.flat, selected_esps, strict=False):
        for label, table in fingerprints.items():
            if esp not in table.index.get_level_values("ESP"):
                continue
            values = table.xs(esp, level="ESP")[family].dropna()
            x = values.index.get_level_values("subcarrier_number")
            line_style = {"linewidth": 1.6, **(styles or {}).get(label, {})}
            (line,) = ax.plot(x, values.to_numpy(), label=label, **line_style)
            if spreads is not None and label in spreads:
                sd = spreads[label].xs(esp, level="ESP")[family].reindex(values.index)
                ax.fill_between(
                    x,
                    (values - sd).to_numpy(),
                    (values + sd).to_numpy(),
                    color=line.get_color(),
                    alpha=0.2,
                    linewidth=0,
                )
        for number in (marked_subcarriers or {}).get(esp, ()):
            ax.axvline(number, color="0.4", linestyle=":", linewidth=0.9, zorder=0)
        ax.set_title(esp.upper())
        ax.set_xlabel("Retained subcarrier number")
        ax.set_ylabel(FEATURE_LABELS[family])
        ax.grid(alpha=0.25)
        if len(fingerprints) > 1:
            ax.legend(fontsize=8)

    for ax in axes.flat[len(selected_esps) :]:
        ax.set_visible(False)
    fig.suptitle(title or f"{FEATURE_LABELS[family]} across retained subcarriers")
    _save_and_show(fig, save_path, show=show)


def plot_fingerprint_esp_overlay(  # noqa: PLR0913
    table: pd.DataFrame,
    *,
    feature_family: str,
    esps: str | Sequence[str] = "all",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Overlay every ESP of one organized fingerprint on a single axis."""
    family = canonical_feature_family(feature_family)
    selected_esps = resolve_esps(table, esps)
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    for esp in selected_esps:
        values = table.xs(esp, level="ESP")[family].dropna()
        ax.plot(
            values.index.get_level_values("subcarrier_number"),
            values.to_numpy(),
            linewidth=1.2,
            alpha=0.85,
            label=esp.upper(),
        )
    ax.set(
        title=title or f"ESP overlay: {FEATURE_LABELS[family]}",
        xlabel="Retained subcarrier number",
        ylabel=FEATURE_LABELS[family],
    )
    ax.grid(alpha=0.25)
    ax.legend(ncol=min(5, max(1, len(selected_esps))), fontsize=8)
    _save_and_show(fig, save_path, show=show)


def plot_raw_tone_profiles(
    profiles: dict[str, pd.DataFrame],
    *,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot raw per-tone mean magnitude and CV, marking pilots and tones the selection drops.

    ``profiles`` maps a label to a table from ``data_quality.raw_tone_profile``. Pilot tones
    are dotted vertical lines; dropped raw positions (DC, guard band, invalid) are crosses.
    """
    fig, (ax_mean, ax_cv) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout="constrained")
    for label, profile in profiles.items():
        ordered = profile.sort_values("tone")
        kept = ordered["retained_index"].notna()
        (line,) = ax_mean.plot(
            ordered["tone"], ordered["mean_magnitude"], marker=".", linewidth=1.2, label=label
        )
        ax_cv.plot(
            ordered["tone"], ordered["cv"], marker=".", linewidth=1.2, color=line.get_color()
        )
        for ax, column in ((ax_mean, "mean_magnitude"), (ax_cv, "cv")):
            ax.scatter(
                ordered.loc[~kept, "tone"],
                ordered.loc[~kept, column],
                marker="x",
                s=40,
                color=line.get_color(),
                zorder=3,
            )
    pilots = next(iter(profiles.values())).query("is_pilot")["tone"]
    for ax in (ax_mean, ax_cv):
        for tone in pilots:
            ax.axvline(tone, color="0.4", linestyle=":", linewidth=0.9, zorder=0)
        ax.grid(alpha=0.25)
    ax_mean.set_ylabel("Mean raw |H|")
    ax_cv.set_ylabel("CV over packets")
    ax_cv.set_xlabel("Physical tone (dotted = pilot, x = dropped by selection)")
    ax_mean.legend(fontsize=8, ncol=2)
    fig.suptitle(title or "Raw CSI tone profiles")
    _save_and_show(fig, save_path, show=show)


def plot_metric_by_esp(  # noqa: PLR0913
    table: pd.DataFrame,
    *,
    metric: str,
    hue: str | None = None,
    ylabel: str | None = None,
    reference: float | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Box plots of one metric per ESP, optionally split by ``hue`` (e.g. trial or user)."""
    _validate_columns(table, {"esp", metric} | ({hue} if hue else set()))
    esps = sorted(table["esp"].unique(), key=lambda esp: int(str(esp).removeprefix("esp_")))
    hue_values = sorted(table[hue].dropna().unique()) if hue else [None]
    width = 0.8 / len(hue_values)
    fig, ax = plt.subplots(figsize=(min(14.0, max(8.0, 0.35 * len(esps) * len(hue_values))), 4.5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for hue_index, hue_value in enumerate(hue_values):
        subset = table if hue is None else table.loc[table[hue] == hue_value]
        data = [subset.loc[subset["esp"] == esp, metric].dropna().to_numpy() for esp in esps]
        positions = np.arange(len(esps)) - 0.4 + width * (hue_index + 0.5)
        color = colors[hue_index % len(colors)]
        ax.boxplot(
            data,
            positions=positions,
            widths=width * 0.9,
            patch_artist=True,
            showfliers=False,
            boxprops={"facecolor": color, "alpha": 0.55},
            medianprops={"color": "black"},
        )
        if hue is not None:
            ax.plot([], [], color=color, linewidth=6, alpha=0.55, label=f"{hue} {hue_value}")
    if reference is not None:
        ax.axhline(reference, color="0.3", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(esps)))
    ax.set_xticklabels([str(esp).upper() for esp in esps], rotation=45, ha="right")
    ax.set_ylabel(ylabel or metric)
    ax.grid(axis="y", alpha=0.25)
    if hue is not None:
        ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    _save_and_show(fig, save_path, show=show)


def plot_floor_plan_metric(  # noqa: PLR0913
    values: pd.Series,
    *,
    label: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = "{:.2f}",
    annotate: bool = True,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Draw any per-location metric (Series indexed by location label) on the floor plan."""
    records = []
    for location, value in values.items():
        match = LOCATION_PATTERN.fullmatch(_normalize_location_label(location))
        if match is None or match.group("row") not in FLOOR_PLAN_ROWS:
            continue
        records.append(
            {
                "row_idx": FLOOR_PLAN_ROWS.index(match.group("row")),
                "col_idx": int(match.group("column")) - 1,
                "value": float(value),
            }
        )
    if not records:
        print("No valid locations for the floor-plan metric.")
        return
    finite = np.array([record["value"] for record in records], dtype=float)
    norm = mcolors.Normalize(
        vmin=float(np.nanmin(finite)) if vmin is None else vmin,
        vmax=float(np.nanmax(finite)) if vmax is None else vmax,
    )
    fig = _render_floor_plan_panel(
        records,
        metric_key="value",
        cmap_name=cmap,
        norm=norm,
        metric_label=label,
        fmt_fn=fmt.format,
        annotate=annotate,
        n_rows=len(FLOOR_PLAN_ROWS),
        n_cols=max(record["col_idx"] for record in records) + 1,
    )
    _save_and_show(fig, save_path, show=show)


def plot_shift_vs_localization(  # noqa: PLR0913
    merged: pd.DataFrame,
    *,
    shift_metrics: Sequence[str],
    performance_metrics: Sequence[str],
    hue: str = "user",
    labels: dict[str, str] | None = None,
    colors: dict[object, str] | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Scatter grid of shift measures (columns) against localization metrics (rows).

    Each panel title reports the pooled Spearman correlation. ``colors`` maps a ``hue``
    value to its colour (default: the Matplotlib cycle).
    """
    labels = labels or {}
    fig, axes = plt.subplots(
        len(performance_metrics),
        len(shift_metrics),
        figsize=(3.6 * len(shift_metrics), 3.1 * len(performance_metrics)),
        squeeze=False,
        layout="constrained",
    )
    for row, performance_metric in enumerate(performance_metrics):
        for col, shift_metric in enumerate(shift_metrics):
            ax = axes[row, col]
            for hue_value, group in merged.groupby(hue):
                ax.scatter(
                    group[shift_metric],
                    group[performance_metric],
                    s=14,
                    alpha=0.7,
                    color=(colors or {}).get(hue_value),
                    label=f"{hue} {hue_value}",
                )
            valid = merged[[shift_metric, performance_metric]].dropna()
            rho = spearmanr(valid[shift_metric], valid[performance_metric]).statistic
            ax.set_title(f"Spearman rho = {rho:.2f} (n={len(valid)})", fontsize=9)
            ax.set_xlabel(labels.get(shift_metric, shift_metric), fontsize=9)
            ax.set_ylabel(labels.get(performance_metric, performance_metric), fontsize=9)
            ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=7)
    _save_and_show(fig, save_path, show=show)


TRIAL_LINESTYLES = {"01": "-", "02": "--"}
TRIAL_MARKERS = {"01": "o", "02": "s"}


def user_trial_styles(labels: Sequence[str]) -> dict[str, dict[str, object]]:
    """Colour per user and line style per trial for ``"User XX / TYY"`` labels."""
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    users = sorted({label.split(" / ")[0] for label in labels})
    styles = {}
    for label in labels:
        user, trial = label.split(" / ")
        styles[label] = {
            "color": colors[users.index(user) % len(colors)],
            "linestyle": TRIAL_LINESTYLES.get(trial.removeprefix("T"), ":"),
        }
    return styles


def _covariance_ellipse(row: pd.Series, *, n_std: float = 1.0, **kwargs: object) -> Ellipse | None:
    """Ellipse patch of one centroid row (``dim1``, ``dim2``, ``var1``, ``var2``, ``cov12``)."""
    from matplotlib.patches import Ellipse  # noqa: PLC0415

    covariance = np.array([[row["var1"], row["cov12"]], [row["cov12"], row["var2"]]], dtype=float)
    if not np.isfinite(covariance).all():
        return None
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    angle = float(np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1])))
    width, height = 2 * n_std * np.sqrt(eigenvalues[::-1])
    return Ellipse((row["dim1"], row["dim2"]), width, height, angle=angle, **kwargs)


def plot_fingerprint_embedding(  # noqa: C901, PLR0913
    panels: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    *,
    color_by: str = "location",
    marker_by: str | None = "trial",
    reference: dict[str, pd.DataFrame] | None = None,
    show_points: bool = True,
    xlabel: str = "Dimension 1",
    ylabel: str = "Dimension 2",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Bubble map of fingerprints in a 2-D embedding, one panel per entry of ``panels``.

    Each panel is ``(windows, centroids)`` from ``embed_windows`` and ``centroid_table``.
    Every group gets faint window dots, a centroid marker and a 1-SD covariance ellipse,
    coloured by ``color_by`` with markers/line styles by ``marker_by`` (trial 01 solid
    circle, trial 02 dashed square). ``reference`` (same panel keys) adds labelled grey
    centroids, e.g. the trial-01 centroids of the neighbouring positions, as a scale.
    """
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.0 * len(panels), 5.2), squeeze=False, layout="constrained"
    )
    for ax, (panel_title, (windows, centroids)) in zip(axes.flat, panels.items(), strict=True):
        color_values = sorted(centroids[color_by].unique())
        for ref_row in (reference or {}).get(panel_title, pd.DataFrame()).itertuples():
            ax.scatter(ref_row.dim1, ref_row.dim2, color="0.6", marker="x", s=40, zorder=2)
            ax.annotate(
                str(ref_row.location),
                (ref_row.dim1, ref_row.dim2),
                fontsize=7,
                color="0.4",
                xytext=(3, 3),
                textcoords="offset points",
            )
        for _, row in centroids.iterrows():
            color = colors[color_values.index(row[color_by]) % len(colors)]
            trial_key = str(row[marker_by]) if marker_by else "01"
            if show_points:
                mask = windows[color_by].eq(row[color_by])
                if marker_by:
                    mask &= windows[marker_by].eq(row[marker_by])
                for key in ("user", "trial", "location"):
                    if key in centroids.columns:
                        mask &= windows[key].eq(row[key])
                ax.scatter(
                    windows.loc[mask, "dim1"],
                    windows.loc[mask, "dim2"],
                    color=color,
                    s=6,
                    alpha=0.18,
                    linewidths=0,
                    marker=TRIAL_MARKERS.get(trial_key, "o"),
                )
            ellipse = _covariance_ellipse(
                row,
                facecolor=color,
                edgecolor=color,
                alpha=0.25,
                linestyle=TRIAL_LINESTYLES.get(trial_key, "-"),
                linewidth=1.5,
            )
            if ellipse is not None:
                ax.add_patch(ellipse)
            ax.scatter(
                row["dim1"],
                row["dim2"],
                color=color,
                edgecolor="black",
                s=70,
                zorder=3,
                marker=TRIAL_MARKERS.get(trial_key, "o"),
            )
        for index, value in enumerate(color_values):
            ax.scatter([], [], color=colors[index % len(colors)], label=f"{color_by} {value}")
        if marker_by:
            present = set(centroids[marker_by].astype(str))
            for key, marker in TRIAL_MARKERS.items():
                if key in present:
                    ax.scatter([], [], color="0.3", marker=marker, label=f"{marker_by} {key}")
        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    if title:
        fig.suptitle(title)
    _save_and_show(fig, save_path, show=show)


def plot_centroid_shift_arrows(  # noqa: PLR0913
    panels: dict[str, pd.DataFrame],
    *,
    trials: tuple[str, str] = ("01", "02"),
    xlabel: str = "Dimension 1",
    ylabel: str = "Dimension 2",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Arrows from each position's trial-A centroid to its trial-B centroid.

    ``panels`` maps a panel title to the centroid table of one user (``centroid_table``).
    Trial-A centroids are labelled and coloured by room, so an arrow ending next to another
    label shows the session moving that fingerprint onto a different position.
    """
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.5 * len(panels), 5.6), squeeze=False, layout="constrained"
    )
    for ax, (panel_title, centroids) in zip(axes.flat, panels.items(), strict=True):
        frame = centroids.assign(room=centroids["location"].map(room_label_for_location))
        rooms = sorted(frame["room"].unique())
        a = frame.loc[frame["trial"] == trials[0]].set_index("location")
        b = frame.loc[frame["trial"] == trials[1]].set_index("location")
        for location, row in a.iterrows():
            color = colors[rooms.index(row["room"]) % len(colors)]
            ax.scatter(row["dim1"], row["dim2"], color=color, s=28, zorder=3)
            ax.annotate(
                location,
                (row["dim1"], row["dim2"]),
                fontsize=6.5,
                xytext=(2, 2),
                textcoords="offset points",
            )
            if location in b.index:
                end = b.loc[location]
                ax.annotate(
                    "",
                    xy=(end["dim1"], end["dim2"]),
                    xytext=(row["dim1"], row["dim2"]),
                    arrowprops={"arrowstyle": "->", "color": color, "alpha": 0.7, "lw": 1.0},
                )
        for index, room in enumerate(rooms):
            ax.scatter([], [], color=colors[index % len(colors)], label=f"Room {room}")
        ax.set_title(panel_title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, title=f"T{trials[0]} -> T{trials[1]}")
    if title:
        fig.suptitle(title)
    _save_and_show(fig, save_path, show=show)


# ---------------------------------------------------------------------------
# Position-centred floor plans and charts (Fingerprint_Analysis.ipynb)
# ---------------------------------------------------------------------------

FLOOR_PLAN_COLUMNS = 14
DISTANCE_UNIT_LABEL = "m"
# Okabe-Ito hues in a fixed order: rooms, and the two paired test sets.
ROOM_COLORS = {1: "#56B4E9", 2: "#E69F00", 3: "#009E73"}
TEST_SET_COLORS = {"within": "#0072B2", "cross": "#D55E00"}
TEST_SET_LABELS = {"within": "Same session (held-out blocks)", "cross": "Next session (Trial 02)"}
FLOW_COLORS = {True: "#0072B2", False: "#D55E00"}  # same room / other room
NEUTRAL_INK = "#333333"
CHANCE_COLOR = "#8c8c8c"


def _location_cell(location: object) -> tuple[int, int] | None:
    """(row index, column index) of a grid label on the floor plan, or None."""
    match = LOCATION_PATTERN.fullmatch(_normalize_location_label(location))
    if match is None or match.group("row") not in FLOOR_PLAN_ROWS:
        return None
    return FLOOR_PLAN_ROWS.index(match.group("row")), int(match.group("column")) - 1


def _floor_axes(ax: Axes, *, ticks: bool = True, fontsize: float = 8) -> None:
    """Room-coloured empty floor plan with row/column labels."""
    import matplotlib.patches as mpatches  # noqa: PLC0415

    n_rows, n_cols = len(FLOOR_PLAN_ROWS), FLOOR_PLAN_COLUMNS
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    _draw_floor_background(ax, n_rows, n_cols, mpatches)
    ax.set_aspect("equal")
    if ticks:
        ax.set_xticks(range(n_cols), [str(index + 1) for index in range(n_cols)], fontsize=fontsize)
        ax.set_yticks(range(n_rows), list(FLOOR_PLAN_ROWS), fontsize=fontsize)
        ax.tick_params(length=0)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _draw_value_cells(  # noqa: PLR0913
    ax: Axes,
    values: pd.Series,
    *,
    cmap: mcolors.Colormap,
    norm: mcolors.Normalize,
    texts: pd.Series | None = None,
    fmt: str = "{:.2f}",
    fontsize: float = 6.5,
    outline: Sequence[str] = (),
) -> None:
    """Colour one cell per location (Series index) and write its value or ``texts``."""
    import matplotlib.patches as mpatches  # noqa: PLC0415

    outlined = {_normalize_location_label(location) for location in outline}
    for location, value in values.items():
        cell = _location_cell(location)
        if cell is None:
            continue
        row, col = cell
        missing = value is None or not np.isfinite(float(value))
        face = (0.85, 0.85, 0.85, 1.0) if missing else tuple(cmap(norm(float(value))))
        is_outlined = _normalize_location_label(location) in outlined
        ax.add_patch(
            mpatches.Rectangle(
                (col - 0.45, row - 0.45),
                0.9,
                0.9,
                facecolor=face,
                edgecolor=NEUTRAL_INK if is_outlined else "white",
                linewidth=2.2 if is_outlined else 0.5,
                zorder=1,
            )
        )
        if texts is not None:
            text = texts.get(location)
        else:
            text = None if missing else fmt.format(float(value))
        if text:
            brightness = 0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2]
            ax.text(
                col,
                row,
                str(text),
                ha="center",
                va="center",
                fontsize=fontsize,
                color="black" if brightness > 0.55 else "white",  # noqa: PLR2004
                zorder=2,
                linespacing=0.9,
            )


def plot_floor_plan_panels(  # noqa: PLR0913
    panels: dict[str, pd.Series],
    *,
    label: str,
    cmap: str = "Blues",
    vmin: float = 0.0,
    vmax: float = 1.0,
    norm: mcolors.Normalize | None = None,
    texts: dict[str, pd.Series] | None = None,
    fmt: str = "{:.0%}",
    ncols: int | None = None,
    title: str | None = None,
    note: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Floor plans side by side (one per panel title), on one shared colour scale.

    Each ``panels`` value is a Series indexed by location. ``texts`` (same keys) replaces
    the default ``fmt`` cell labels, e.g. to add "2/3" volunteer agreement.
    """
    ncols = ncols or len(panels)
    nrows = -(-len(panels) // ncols)
    # A single column of panels is made wider and each row only as tall as one floor plan
    # (6 x 14 cells, equal aspect), so stacked maps don't leave blank space between them.
    figsize = (8.0, 3.4 * nrows + 0.6) if ncols == 1 else (6.4 * ncols, 3.4 * nrows + 0.6)
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, layout="constrained")
    norm = norm or mcolors.Normalize(vmin=vmin, vmax=vmax)
    colormap = plt.colormaps[cmap]
    for ax, (panel_title, values) in zip(axes.flat, panels.items(), strict=False):
        _floor_axes(ax)
        _draw_value_cells(
            ax,
            values,
            cmap=colormap,
            norm=norm,
            texts=(texts or {}).get(panel_title),
            fmt=fmt,
        )
        ax.set_title(panel_title, fontsize=10.5)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    mappable = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    colorbar = fig.colorbar(mappable, ax=axes, shrink=0.85, pad=0.02)
    colorbar.set_label(label, fontsize=9.5)
    if title:
        fig.suptitle(title, fontsize=12)
    if note:
        fig.text(0.01, 0.0, note, fontsize=8.5, color=NEUTRAL_INK, va="bottom")
    _save_and_show(fig, save_path, show=show)


def plot_floor_plan_order(  # noqa: PLR0913
    schedule: pd.DataFrame,
    *,
    users: Sequence[str],
    trials: Sequence[str] = ("01", "02"),
    vmax: float = 60.0,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """When each position was recorded: sweep order as text, minutes before Z-0 as colour.

    Thick outline = first recording after a break; hatched = recorded after ``Z-0`` or
    on another day than ``Z-0`` (no colour).
    """
    import matplotlib.patches as mpatches  # noqa: PLC0415

    fig, axes = plt.subplots(
        len(users),
        len(trials),
        figsize=(6.0 * len(trials), 2.9 * len(users) + 0.8),
        squeeze=False,
        layout="constrained",
    )
    colormap = plt.colormaps["YlOrBr"]
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax)
    for row, user in enumerate(users):
        for col, trial in enumerate(trials):
            ax = axes[row, col]
            _floor_axes(ax, fontsize=7)
            session = schedule.loc[schedule["user"].eq(user) & schedule["trial"].eq(trial)]
            if session.empty:
                ax.set_title(f"Volunteer {user} / Trial {trial}: not recorded", fontsize=9.5)
                continue
            indexed = session.set_index("location")
            minutes = indexed["minutes_to_z0"].where(~indexed["after_z0"])
            texts = indexed["order"].map(lambda order: "" if pd.isna(order) else str(int(order)))
            _draw_value_cells(
                ax,
                minutes.clip(lower=0),
                cmap=colormap,
                norm=norm,
                texts=texts,
                outline=indexed.index[indexed["after_break"]],
            )
            for location in indexed.index[indexed["after_z0"] | ~indexed["same_day_as_z0"]]:
                cell = _location_cell(location)
                if cell is not None:
                    ax.add_patch(
                        mpatches.Rectangle(
                            (cell[1] - 0.45, cell[0] - 0.45),
                            0.9,
                            0.9,
                            fill=False,
                            hatch="////",
                            edgecolor=NEUTRAL_INK,
                            linewidth=0,
                            zorder=1.5,
                        )
                    )
            date = session.loc[session["same_day_as_z0"], "date"].mode()
            span = session["minutes_from_start"].max()
            ax.set_title(
                f"Volunteer {user} / Trial {trial} ({date.iloc[0] if len(date) else '?'}, "
                f"{span:.0f} min)",
                fontsize=9.5,
            )
    mappable = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    colorbar = fig.colorbar(mappable, ax=axes, shrink=0.7, pad=0.02, extend="max")
    colorbar.set_label("Minutes before the Z-0 (empty-room) recording", fontsize=9)
    fig.suptitle(
        title or "Recording order (number) and time before the Z-0 baseline (colour)",
        fontsize=12,
    )
    fig.text(
        0.01,
        0.0,
        "Thick outline: first position after a break.  Hatched: recorded after Z-0 or on "
        "another day.",
        fontsize=8.5,
        color=NEUTRAL_INK,
        va="bottom",
    )
    _save_and_show(fig, save_path, show=show)


def plot_position_dumbbell(  # noqa: PLR0913
    scores: pd.DataFrame,
    *,
    metric: str = "f1",
    label: str = "F1 score",
    user: str = "all",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Every position's score in the same session and in the next one, grouped by room."""
    pooled = scores.loc[scores["user"].eq(user)]
    wide = pooled.pivot_table(index=["room", "location"], columns="test_set", values=metric)
    wide = wide.reset_index().sort_values(["room", "cross", "within"], ascending=[True, True, True])
    rooms = sorted(wide["room"].dropna().unique())
    counts = [int(wide["room"].eq(room).sum()) for room in rooms]
    fig, axes = plt.subplots(
        len(rooms),
        1,
        figsize=(7.2, 0.17 * sum(counts) + 1.6),
        sharex=True,
        gridspec_kw={"height_ratios": counts},
        layout="constrained",
    )
    axes = np.atleast_1d(axes)
    for ax, room in zip(axes, rooms, strict=True):
        rows = wide.loc[wide["room"].eq(room)].reset_index(drop=True)
        y = np.arange(len(rows))
        ax.hlines(y, rows["within"], rows["cross"], color="#bfbfbf", linewidth=1.6, zorder=1)
        for test_set in ("within", "cross"):
            ax.scatter(
                rows[test_set],
                y,
                s=30,
                color=TEST_SET_COLORS[test_set],
                edgecolor="white",
                linewidth=0.8,
                zorder=2,
                label=TEST_SET_LABELS[test_set],
            )
        ax.set_yticks(y, rows["location"], fontsize=7)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_ylabel(f"Room {int(room)}", fontsize=10)
        ax.grid(axis="x", alpha=0.25)
        ax.axvline(1.0, color=CHANCE_COLOR, linestyle=":", linewidth=1)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, fontsize=8.5, frameon=False
    )
    axes[-1].set_xlim(-0.02, 1.02)
    axes[-1].set_xlabel(f"{label} (dotted line = perfect)", fontsize=9.5)
    if title:
        fig.suptitle(title, fontsize=12)
    _save_and_show(fig, save_path, show=show)


# One IEEE column: small fonts, thin axes, TrueType fonts embedded in the PDF.
ARTICLE_STYLE = {
    "font.size": 8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def plot_error_cdf_with_chance(  # noqa: PLR0913
    errors: dict[str, np.ndarray],
    *,
    chance: np.ndarray,
    colors: dict[str, str] | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Article-ready cumulative distance-error curves next to a uniform random guess.

    Sized for one IEEE column (3.5 in), with TrueType fonts embedded in the PDF and no
    title by default (the caption carries it). Curves differ in line style as well as
    colour, so they survive grayscale printing.
    """
    linestyles = ("-", (0, (5, 1.5)), (0, (3, 1, 1, 1)), "--", (0, (1, 1)))
    finite = [np.asarray(v, dtype=float)[np.isfinite(v)] for v in [*errors.values(), chance]]
    x_max = float(np.ceil(max(values.max() for values in finite if values.size)))

    def _ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ordered = np.sort(np.asarray(values, dtype=float)[np.isfinite(values)])
        y = np.linspace(0, 1, len(ordered) + 1)
        # Start at (0, 0) and run every curve to the common right edge.
        return np.concatenate([[0.0], ordered, [x_max]]), np.concatenate([y, [1.0]])

    with plt.rc_context(ARTICLE_STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
        for linestyle, (label, values) in zip(linestyles, errors.items(), strict=False):
            x, y = _ecdf(values)
            ax.step(
                x,
                y,
                where="post",
                linewidth=1.5,
                linestyle=linestyle,
                color=(colors or {}).get(label),
                label=label,
            )
        x, y = _ecdf(chance)
        ax.step(
            x,
            y,
            where="post",
            linewidth=1.2,
            linestyle=":",
            color=CHANCE_COLOR,
            label="Random guess",
        )
        ax.set_xlabel(f"Localization error ({DISTANCE_UNIT_LABEL})")
        ax.set_ylabel("CDF")
        ax.set_xlim(0, x_max)
        ax.set_ylim(0, 1.01)
        ax.xaxis.set_major_locator(plt.MultipleLocator(2))
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(loc="lower right", frameon=False, handlelength=2.6)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if title:
            ax.set_title(title)
        _save_and_show(fig, save_path, show=show)


USER_MARKERS = ("o", "s", "^", "v", "D", "P")


def plot_user_metric_slope(  # noqa: PLR0913
    per_user: dict[str, dict[str, float]],
    *,
    label: str = "Position accuracy",
    chance: float | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Article-ready slope graph from the same session (left) to the next session (right).

    ``per_user`` maps a test set (``within`` / ``cross``) to ``{user: value}``. Each
    volunteer is a thin line with its own marker; the thick line is the mean, with the
    sample SD across volunteers (ddof=1) as error bars at both ends. Sized for one IEEE
    column, no title by default.
    """
    from matplotlib.lines import Line2D  # noqa: PLC0415

    test_sets = [name for name in TEST_SET_COLORS if name in per_user]
    users = sorted(set.intersection(*(set(per_user[name]) for name in test_sets)))
    values = np.array([[per_user[name][user] for name in test_sets] for user in users])
    means = values.mean(axis=0)
    sds = values.std(axis=0, ddof=1) if len(users) > 1 else np.zeros(len(test_sets))
    x = np.arange(len(test_sets))
    colors = [TEST_SET_COLORS[name] for name in test_sets]
    short_labels = {"within": "Same session", "cross": "Next session"}

    with plt.rc_context(ARTICLE_STYLE):
        fig, ax = plt.subplots(figsize=(3.5, 2.7), layout="constrained")
        handles = []
        for marker, user, row in zip(USER_MARKERS, users, values, strict=False):
            ax.plot(x, row, color="#bfbfbf", linewidth=0.9, zorder=1)
            ax.scatter(
                x, row, s=22, marker=marker, c=colors, edgecolor="white", linewidth=0.5, zorder=2
            )
            handles.append(
                Line2D(
                    [],
                    [],
                    color="#bfbfbf",
                    marker=marker,
                    markerfacecolor="#8c8c8c",
                    markeredgecolor="white",
                    markersize=5,
                    label=f"Vol. {user}: " + " \u2192 ".join(f"{value:.3f}" for value in row),
                )
            )
        # The mean sits just outside each column so it never hides a volunteer's point.
        mean_x = x + np.where(x == 0, -0.12, 0.12)
        ax.plot(mean_x, means, color=NEUTRAL_INK, linewidth=2, zorder=3)
        ax.errorbar(
            mean_x,
            means,
            yerr=sds,
            fmt="none",
            ecolor=NEUTRAL_INK,
            elinewidth=1,
            capsize=3,
            zorder=3,
        )
        ax.scatter(
            mean_x, means, s=36, marker="D", c=colors, edgecolor="white", linewidth=0.6, zorder=4
        )
        handles.append(Line2D([], [], color=NEUTRAL_INK, linewidth=2, label="Mean \u00b1 SD"))
        for xi, mean, sd in zip(mean_x, means, sds, strict=True):
            left = xi < x.mean()
            ax.text(
                xi + (-0.09 if left else 0.09),
                mean,
                f"{mean:.3f}\n\u00b1 {sd:.3f}",
                ha="right" if left else "left",
                va="center",
                fontsize=7,
                fontweight="bold",
                color=NEUTRAL_INK,
            )
        if chance is not None:
            ax.axhline(chance, color=CHANCE_COLOR, linestyle=":", linewidth=1)
            handles.append(
                Line2D([], [], color=CHANCE_COLOR, linestyle=":", label=f"Chance ({chance:.3f})")
            )
        ax.set_xticks(x, [short_labels.get(name, TEST_SET_LABELS[name]) for name in test_sets])
        ax.set_xlim(-0.75, len(test_sets) - 0.25)
        ax.set_ylim(0, 1.0)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.2))
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.legend(handles=handles, frameon=False, loc="center right", fontsize=6.5)
        if title:
            ax.set_title(title)
        _save_and_show(fig, save_path, show=show)


def plot_floor_plan_flow(  # noqa: PLR0913
    panels: dict[str, pd.DataFrame],
    *,
    inflation: dict[str, pd.Series] | None = None,
    min_inflation: float = 2.0,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Where each position's windows go: one arrow to its most frequent destination.

    ``panels`` maps a panel title to a ``top_destinations`` table. Arrow width follows the
    share of windows that take it; colour tells same-room from other-room moves. A dark
    dot means the position is mostly found at home (dot size = share). ``inflation``
    (location -> predicted share / true share) draws rings around positions that absorb
    at least ``min_inflation`` times their own share of predictions.
    """
    from matplotlib.lines import Line2D  # noqa: PLC0415
    from matplotlib.patches import Circle, FancyArrowPatch  # noqa: PLC0415

    fig, axes = plt.subplots(
        1, len(panels), figsize=(6.6 * len(panels), 4.2), squeeze=False, layout="constrained"
    )
    for ax, (panel_title, destinations) in zip(axes.flat, panels.items(), strict=True):
        _floor_axes(ax)
        for location in destinations["true_location"]:
            cell = _location_cell(location)
            if cell is not None:
                ax.plot(cell[1], cell[0], "o", color="#9a9a9a", markersize=2.5, zorder=2)
        for row in destinations.itertuples(index=False):
            start, end = _location_cell(row.true_location), _location_cell(row.pred_location)
            if start is None or end is None:
                continue
            if row.correct:
                ax.plot(
                    start[1],
                    start[0],
                    "o",
                    color=NEUTRAL_INK,
                    markersize=4 + 9 * row.share,
                    zorder=3,
                )
                continue
            ax.add_patch(
                FancyArrowPatch(
                    (start[1], start[0]),
                    (end[1], end[0]),
                    arrowstyle="-|>",
                    mutation_scale=7 + 6 * row.share,
                    linewidth=0.6 + 3.2 * row.share,
                    color=FLOW_COLORS[bool(row.same_room)],
                    alpha=0.85,
                    shrinkA=3,
                    shrinkB=4,
                    connectionstyle="arc3,rad=0.12",
                    zorder=4,
                )
            )
        for location, factor in (inflation or {}).get(panel_title, pd.Series(dtype=float)).items():
            cell = _location_cell(location)
            if cell is None or not np.isfinite(factor) or factor < min_inflation:
                continue
            radius = min(0.25 + 0.08 * np.sqrt(factor), 0.6)
            ax.add_patch(
                Circle(
                    (cell[1], cell[0]),
                    radius,
                    fill=False,
                    edgecolor=NEUTRAL_INK,
                    linewidth=1.6,
                    zorder=5,
                )
            )
            ax.text(
                cell[1] + radius * 0.75,
                cell[0] - radius * 0.75,
                f"×{factor:.0f}",  # noqa: RUF001
                fontsize=7.5,
                fontweight="bold",
                color=NEUTRAL_INK,
                zorder=6,
            )
        ax.set_title(panel_title, fontsize=10.5)
    handles = [
        Line2D(
            [],
            [],
            color=FLOW_COLORS[True],
            linewidth=2.4,
            label="Mistaken for a spot in the same room",
        ),
        Line2D(
            [],
            [],
            color=FLOW_COLORS[False],
            linewidth=2.4,
            label="Mistaken for a spot in another room",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color=NEUTRAL_INK,
            linestyle="",
            markersize=7,
            label="Mostly found at home",
        ),
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="none",
            markeredgecolor=NEUTRAL_INK,
            linestyle="",
            markersize=11,
            label=f"Attractor: predicted ×N more often than it occurs (N ≥ {min_inflation:g})",  # noqa: RUF001
        ),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, fontsize=8.5, frameon=False)
    fig.suptitle(title or "Where does each position end up in the next session?", fontsize=12)
    _save_and_show(fig, save_path, show=show)


def plot_case_destinations(  # noqa: PLR0913
    flow: pd.DataFrame,
    cases: pd.DataFrame,
    *,
    metric: str = "f1",
    ncols: int = 3,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """For each case position, the share of its next-session windows landing on each cell."""
    nrows = -(-len(cases) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5.0 * ncols, 2.9 * nrows + 0.6), squeeze=False, layout="constrained"
    )
    colormap = plt.colormaps["Blues"]
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    for ax, case in zip(axes.flat, cases.itertuples(index=False), strict=False):
        _floor_axes(ax, fontsize=6.5)
        shares = flow.loc[flow["true_location"].eq(case.location)].set_index("pred_location")[
            "share"
        ]
        _draw_value_cells(
            ax,
            shares,
            cmap=colormap,
            norm=norm,
            texts=pd.Series(
                {
                    location: f"{share:.0%}"
                    if share >= 0.1 or location == case.location  # noqa: PLR2004
                    else ""
                    for location, share in shares.items()
                }
            ),
            outline=[case.location],
        )
        cell = _location_cell(case.location)
        if cell is not None and case.location not in shares.index:
            _draw_value_cells(
                ax,
                pd.Series({case.location: 0.0}),
                cmap=colormap,
                norm=norm,
                texts=pd.Series({case.location: "0%"}),
                outline=[case.location],
            )
        ax.set_title(
            f"{case.location} (Room {int(case.room)}): {case.group}, "
            f"{metric.upper()} {getattr(case, metric):.2f}",
            fontsize=9.5,
        )
    for ax in axes.flat[len(cases) :]:
        ax.set_visible(False)
    mappable = plt.cm.ScalarMappable(cmap=colormap, norm=norm)
    colorbar = fig.colorbar(mappable, ax=axes, shrink=0.8, pad=0.02)
    colorbar.set_label("Share of the position's next-session windows", fontsize=9)
    fig.suptitle(
        title or "Case positions: where their next-session windows are placed (outlined = truth)",
        fontsize=12,
    )
    _save_and_show(fig, save_path, show=show)


def plot_esp_position_heatmap(  # noqa: PLR0913
    table: pd.DataFrame,
    *,
    location_order: Sequence[str],
    room_anchor_pairs: dict[str, list[tuple[str, str]]],
    value: str = "ratio",
    vmax: float | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Position x anchor map of how much more the fingerprint changes across sessions.

    Columns follow ``room_anchor_pairs`` (each room's 2.4 GHz anchors, then its 5 GHz
    ones); rows follow ``location_order``. Cells of a position's own-room anchors are
    outlined.
    """
    import matplotlib.patches as mpatches  # noqa: PLC0415

    columns = []
    groups = []
    for room, pairs in room_anchor_pairs.items():
        room_columns = [pair[0] for pair in pairs] + [pair[1] for pair in pairs]
        groups.append((room, len(columns), len(columns) + len(room_columns)))
        columns.extend(room_columns)
    wide = table.pivot_table(index="location", columns="esp", values=value).reindex(
        index=list(location_order), columns=columns
    )
    finite = wide.to_numpy(dtype=float)
    upper = vmax or float(np.nanquantile(finite, 0.98))
    norm = mcolors.LogNorm(vmin=1.0, vmax=max(upper, 1.5), clip=True)
    fig, ax = plt.subplots(
        figsize=(0.42 * len(columns) + 2.8, 0.17 * len(wide) + 1.8), layout="constrained"
    )
    image = ax.imshow(
        np.clip(finite, 1.0, None), cmap="Oranges", norm=norm, aspect="auto", interpolation="none"
    )
    room_of = {
        esp: room for room, pairs in room_anchor_pairs.items() for pair in pairs for esp in pair
    }
    for row, location in enumerate(wide.index):
        room = f"Room {room_label_for_location(location)}"
        for col, esp in enumerate(columns):
            if room_of.get(esp) == room:
                ax.add_patch(
                    mpatches.Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        fill=False,
                        edgecolor=NEUTRAL_INK,
                        linewidth=0.7,
                    )
                )
    for _, start, _end in groups[1:]:
        ax.axvline(start - 0.5, color="white", linewidth=3)
    room_ids = [room_label_for_location(location) for location in wide.index]
    for row in range(1, len(room_ids)):
        if room_ids[row] != room_ids[row - 1]:
            ax.axhline(row - 0.5, color="white", linewidth=3)
    ax.set_xticks(range(len(columns)), [esp.removeprefix("esp_") for esp in columns], fontsize=7.5)
    ax.set_yticks(range(len(wide)), wide.index, fontsize=6.5)
    ax.set_xlabel("Anchor (ESP id), grouped by the room it covers: 2.4 GHz, then 5 GHz")
    ax.set_ylabel("Position (grouped by room)")
    secondary = ax.secondary_xaxis("top")
    secondary.set_xticks(
        [(start + end - 1) / 2 for _, start, end in groups], [room for room, _, _ in groups]
    )
    secondary.tick_params(length=0, labelsize=9)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.6, pad=0.02, extend="max")
    ticks = [tick for tick in (1, 1.5, 2, 3, 5, 10, 20) if tick <= norm.vmax]
    colorbar.set_ticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    colorbar.set_label("Change across sessions ÷ change within the session (×)", fontsize=9)  # noqa: RUF001
    ax.set_title(
        title or "Is the session change carried by a few anchors or by all of them?",
        fontsize=11,
    )
    _save_and_show(fig, save_path, show=show)


def plot_rank_agreement(  # noqa: PLR0913
    agreement: pd.DataFrame,
    *,
    columns: dict[str, str],
    reference: str = "All ESPs",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Horizontal bars: how well each ESP subset reproduces the all-ESP position ranking.

    ``columns`` maps a rho column of ``ablation_rank_agreement`` to its panel title.
    """
    rows = agreement.loc[agreement["variant"].ne(reference)].reset_index(drop=True)
    fig, axes = plt.subplots(
        1,
        len(columns),
        figsize=(3.8 * len(columns) + 1.2, 0.3 * len(rows) + 1.4),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    y = np.arange(len(rows))
    for ax, (column, panel_title) in zip(axes.flat, columns.items(), strict=True):
        ax.barh(y, rows[column], height=0.6, color=TEST_SET_COLORS["within"])
        for index, value in enumerate(rows[column]):
            ax.text(
                value + 0.02, index, f"{value:.2f}", va="center", fontsize=7.5, color=NEUTRAL_INK
            )
        ax.axvline(1.0, color=NEUTRAL_INK, linestyle=":", linewidth=1)
        ax.set_xlim(min(0.0, float(rows[column].min()) - 0.05), 1.12)
        ax.set_title(panel_title, fontsize=9.5)
        ax.set_xlabel(f"Spearman ρ with the '{reference}' ranking")  # noqa: RUF001
        ax.grid(axis="x", alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0, 0].set_yticks(y, rows["variant"], fontsize=8.5)
    axes[0, 0].invert_yaxis()
    fig.suptitle(
        title or "Does the position ranking depend on one anchor pair or band?", fontsize=11.5
    )
    _save_and_show(fig, save_path, show=show)


def plot_time_vs_space(  # noqa: PLR0913
    pairs: pd.DataFrame,
    *,
    correlations: pd.DataFrame | None = None,
    minute_bins: Sequence[float] = (0.25, 1, 2, 4, 8, 16, 32, 200),
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Fingerprint distance between two positions against their spatial and time gaps.

    Lines are medians per bin with the interquartile range shaded; every pair of
    positions of one volunteer in one session is a sample.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True, layout="constrained")
    space_bins = np.arange(0.0, float(pairs["grid_distance"].max()) + 2.0, 1.0)
    panels = (
        (
            "grid_distance",
            space_bins,
            f"Distance on the floor ({DISTANCE_UNIT_LABEL})",
            "rho_space",
            "partial_space_given_time",
            "time",
        ),
        (
            "minutes_apart",
            np.asarray(minute_bins, dtype=float),
            "Time between the two recordings (minutes)",
            "rho_time",
            "partial_time_given_space",
            "space",
        ),
    )
    pooled = None if correlations is None else correlations.set_index("user").loc["all"]
    for ax, (column, bins, xlabel, rho, partial, control) in zip(axes, panels, strict=True):
        binned = pairs.assign(bin=pd.cut(pairs[column], bins, include_lowest=True))
        stats = binned.groupby("bin", observed=True)["fingerprint_distance"].describe()
        centres = binned.groupby("bin", observed=True)[column].median()
        ax.plot(centres, stats["50%"], marker="o", color=TEST_SET_COLORS["within"], linewidth=2)
        ax.fill_between(
            centres,
            stats["25%"],
            stats["75%"],
            color=TEST_SET_COLORS["within"],
            alpha=0.18,
            linewidth=0,
        )
        if column == "minutes_apart":
            ax.set_xscale("log")
            ticks = [0.5, 1, 2, 4, 8, 16, 32, 64]
            ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
            ax.minorticks_off()
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.25)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if pooled is not None:
            ax.set_title(
                f"ρ = {pooled[rho]:.2f};  holding {control} fixed: ρ = {pooled[partial]:.2f}",  # noqa: RUF001
                fontsize=9.5,
            )
    axes[0].set_ylabel("Fingerprint distance (median, IQR)")
    fig.suptitle(
        title or "Do fingerprints differ because of where, or when, they were recorded?",
        fontsize=11.5,
    )
    _save_and_show(fig, save_path, show=show)


def plot_schedule_vs_error(  # noqa: PLR0913
    table: pd.DataFrame,
    *,
    timings: dict[str, str],
    metric: str = "mean_error",
    metric_label: str = f"Next-session mean error ({DISTANCE_UNIT_LABEL})",
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Per volunteer: each position's next-session error against when it was recorded.

    ``timings`` maps a timing column of ``schedule_performance_table`` to its row label.
    Points are coloured by room; panel titles give the Spearman rho.
    """
    from matplotlib.lines import Line2D  # noqa: PLC0415

    users = sorted(table["user"].unique())
    fig, axes = plt.subplots(
        len(timings),
        len(users),
        figsize=(3.6 * len(users), 3.0 * len(timings) + 0.6),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for row, (timing, timing_label) in enumerate(timings.items()):
        for col, user in enumerate(users):
            ax = axes[row, col]
            group = table.loc[table["user"].eq(user)].dropna(subset=[timing, metric])
            ax.scatter(
                group[timing],
                group[metric],
                s=18,
                c=group["room"].map(ROOM_COLORS).fillna(CHANCE_COLOR),
                edgecolor="white",
                linewidth=0.5,
            )
            rho = spearmanr(group[timing], group[metric]).statistic if len(group) > 2 else np.nan  # noqa: PLR2004
            ax.set_title(f"Volunteer {user}: ρ = {rho:.2f}", fontsize=9.5)  # noqa: RUF001
            ax.set_xlabel(timing_label, fontsize=8.5)
            ax.grid(alpha=0.25)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        axes[row, 0].set_ylabel(metric_label, fontsize=8.5)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=color, label=f"Room {room}")
        for room, color in ROOM_COLORS.items()
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), fontsize=8.5, frameon=False
    )
    fig.suptitle(
        title or "Is a position's next-session error explained by when it was recorded?",
        fontsize=11.5,
    )
    _save_and_show(fig, save_path, show=show)


# ---------------------------------------------------------------------------
# Generalization: the resolution that survives (utils.generalization)
# ---------------------------------------------------------------------------

# Okabe-Ito hues plus distinct line styles and markers, so conditions survive grayscale.
CONDITION_STYLES = {
    "matched": {"color": "#0072B2", "linestyle": "-", "marker": "o"},
    "matched_session": {"color": "#56B4E9", "linestyle": (0, (1, 1)), "marker": "o"},
    "new_session": {"color": "#D55E00", "linestyle": (0, (5, 1.5)), "marker": "s"},
    "new_person": {"color": "#009E73", "linestyle": (0, (3, 1, 1, 1)), "marker": "^"},
    "new_person_session": {"color": "#CC79A7", "linestyle": "--", "marker": "D"},
}


def _resolution_panels(summary: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """One (title, rows) panel per model, in the order the models appear."""
    return [(str(model), rows) for model, rows in summary.groupby("model", sort=False)]


def plot_resolution_table(  # noqa: PLR0913
    summary: pd.DataFrame,
    *,
    chance: pd.Series,
    condition_labels: dict[str, str],
    ncols: int = 3,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Option 1, heat-table: conditions x resolution levels, one panel per model.

    ``summary`` is ``resolution_summary`` for one band and training split. Cells show
    the mean over folds; the last row is a uniform random guess.
    """
    levels = list(chance.index)
    panels = _resolution_panels(summary)
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(
        nrows,
        min(ncols, len(panels)),
        figsize=(4.0 * min(ncols, len(panels)) + 1.4, 2.2 * nrows + 0.5),
        squeeze=False,
        layout="constrained",
    )
    norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
    for ax, (model, rows) in zip(axes.flat, panels, strict=False):
        table = rows.pivot_table(index="condition", columns="level", values="mean", observed=True)
        table = table.reindex(columns=levels)
        table.index = [condition_labels.get(str(name), str(name)) for name in table.index]
        table.loc["Random guess"] = chance.to_numpy()
        image = ax.imshow(table.to_numpy(dtype=float), cmap="Blues", norm=norm, aspect="auto")
        for (row, col), value in np.ndenumerate(table.to_numpy(dtype=float)):
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 0.6 else NEUTRAL_INK,  # noqa: PLR2004
            )
        ax.set_xticks(range(len(levels)), levels, fontsize=7.5)
        first_column = ax.get_subplotspec().is_first_col()
        ax.set_yticks(range(len(table)), table.index if first_column else [], fontsize=8)
        ax.axhline(len(table) - 1.5, color="white", linewidth=2)
        ax.tick_params(length=0)
        ax.set_title(model, fontsize=10)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    fig.colorbar(image, ax=axes, shrink=0.8, label="Share of windows")
    if title:
        fig.suptitle(title, fontsize=11)
    _save_and_show(fig, save_path, show=show)


def plot_resolution_curves(  # noqa: PLR0913
    summary: pd.DataFrame,
    *,
    chance: pd.Series,
    condition_labels: dict[str, str],
    ncols: int = 3,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Option 2, accuracy vs tolerance: one line per condition, one panel per model.

    The x axis steps from the exact position to the correct room; error bars are the SD
    over folds. The dotted grey line is a uniform random guess.
    """
    levels = list(chance.index)
    panels = _resolution_panels(summary)
    nrows = -(-len(panels) // ncols)
    with plt.rc_context(ARTICLE_STYLE):
        fig, axes = plt.subplots(
            nrows,
            min(ncols, len(panels)),
            figsize=(2.6 * min(ncols, len(panels)), 2.3 * nrows + 0.5),
            squeeze=False,
            sharey=True,
            layout="constrained",
        )
        x = np.arange(len(levels))
        for ax, (model, rows) in zip(axes.flat, panels, strict=False):
            for condition, line in rows.groupby("condition", observed=True, sort=True):
                line = line.set_index("level").reindex(levels)  # noqa: PLW2901
                style = CONDITION_STYLES.get(str(condition), {})
                ax.errorbar(
                    x,
                    line["mean"],
                    yerr=line["std"],
                    markersize=3.5,
                    linewidth=1.3,
                    capsize=2,
                    label=condition_labels.get(str(condition), str(condition)),
                    **style,
                )
            ax.plot(
                x, chance.to_numpy(), ":", color=CHANCE_COLOR, linewidth=1.2, label="Random guess"
            )
            ax.set_xticks(x, levels)
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25, linewidth=0.5)
            ax.set_title(model)
            for spine in ("top", "right"):
                ax.spines[spine].set_visible(False)
        for ax in axes[:, 0]:
            ax.set_ylabel("Share of windows")
        for ax in axes.flat[len(panels) :]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
        if title:
            fig.suptitle(title)
        _save_and_show(fig, save_path, show=show)


def plot_usable_resolution(  # noqa: PLR0913
    usable: pd.DataFrame,
    *,
    levels: Sequence[str],
    condition_labels: dict[str, str],
    target: float,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Option 3, usable resolution: the finest level reaching ``target``, per model.

    ``usable`` is ``usable_resolution`` for one band and training split. Shorter bars are
    better (a finer resolution); a bar to "not reached" means not even the room reaches
    the target.
    """
    steps = [*levels, "not reached"]
    models = list(dict.fromkeys(usable["model"]))
    conditions = [name for name in CONDITION_STYLES if name in set(usable["condition"].astype(str))]
    height = 0.8 / len(conditions)
    fig, ax = plt.subplots(
        figsize=(6.4, 1.0 + 0.22 * len(models) * len(conditions)), layout="constrained"
    )
    for offset, condition in enumerate(conditions):
        rows = usable.loc[usable["condition"].astype(str) == condition].set_index("model")
        reached = [
            rows.loc[model, "usable_level"] if model in rows.index else None for model in models
        ]
        widths = [steps.index(level) + 1 if level is not None else len(steps) for level in reached]
        ax.barh(
            np.arange(len(models)) - 0.4 + (offset + 0.5) * height,
            widths,
            height=height * 0.9,
            color=CONDITION_STYLES[condition]["color"],
            label=condition_labels.get(condition, condition),
        )
    ax.set_xticks(np.arange(1, len(steps) + 1), steps)
    ax.set_xlim(0, len(steps) + 0.3)
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlabel(f"Finest resolution with at least {target:.0%} of windows correct")
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.legend(loc="outside lower center", ncols=3, frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    _save_and_show(fig, save_path, show=show)

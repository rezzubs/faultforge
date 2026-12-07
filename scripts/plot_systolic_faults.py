"""Plot where systolic register faults hit and how much they hurt.

Work-in-progress analysis script for perplexity campaigns. For every result
file in RESULTS_DIR it writes two figures to OUTPUT_DIR:

- `<name>-bits.png`: outcome shares per register and bit, stuck-at-1 above the
  axis and stuck-at-0 below it.
- `<name>-severity.png`: every run as one dot, faulty/golden perplexity per
  register and bit.

Run with:

    uv run --all-packages python scripts/plot_systolic_faults.py RESULTS_DIR OUTPUT_DIR
"""

import json
import math
import sys
from collections import Counter
from compression import zstd
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FuncFormatter,
    NullLocator,
)
from systolic._rust import (
    ArrayConfig,
    Fault,
    PeRegisterKind,
    StuckAtKind,
)

# Hard-coded on purpose, see the encoding paper's failure metric. Golden is
# the fault-free perplexity, unigram the perplexity of the target token
# frequencies of WikiText-2 raw test (seq 1024, stride 512).
_GOLDEN_PERPLEXITY = {
    "openai-community/gpt2": 25.170,
    "HuggingFaceTB/SmolLM2-360M": 10.955,
    "Qwen/Qwen2.5-0.5B": 12.501,
}
_UNIGRAM_PERPLEXITY = {
    "openai-community/gpt2": 1317.527,
    "HuggingFaceTB/SmolLM2-360M": 1057.214,
    "Qwen/Qwen2.5-0.5B": 1102.952,
}

# Runs within this relative distance of golden count as masked. Below it the
# differences are float rounding rather than a real effect.
_MASKED_TOLERANCE = 0.005

# Severity plot y-axis, as multiples of the unigram ratio. Past the unigram
# line the size of the perplexity carries no information (some runs reach
# 1e300, and each model's collapsed state sits at a different ratio), so all
# finite ratios above it are drawn on one row, with non-finite runs on a row
# above that. Each row gets half a decade of the log axis.
_ABOVE_UNIGRAM_ROW = 10**0.25
_NON_FINITE_ROW = 10**0.75

# The experiment always simulates fp32.
_DTYPE_BITS = 32
_EXPONENT_BITS = range(23, 31)
_SIGN_BIT = 31

_REGISTERS_BY_NAME = {
    "activation": PeRegisterKind.Activation,
    "weight": PeRegisterKind.Weight,
    "accumulator": PeRegisterKind.Accumulator,
}
_REGISTER_PLOT_ORDER = ("weight", "activation", "accumulator")

# Validated with the dataviz skill's palette validator: an ordinal blue ramp
# for outcome severity, and categorical slots 1 and 2 for the stuck-at value.
_TEXT_PRIMARY = "#191919"
_TEXT_SECONDARY = "#666666"
_GRID = "#e5e5e5"
_FIELD_SHADE = "#f3f3f3"
_STUCK_AT_ONE_COLOR = "#f47230"
_STUCK_AT_ZERO_COLOR = "#257de0"


class Outcome(Enum):
    MASKED = "masked"
    DEGRADED = "degraded, below unigram"
    CONTEXT_UNAWARE = "unigram or worse"
    NON_FINITE = "non-finite"


# Drawn bottom to top (outward from the axis). Masked isn't drawn: it's the
# rest of each bar's run count.
_DRAWN_OUTCOMES = (Outcome.DEGRADED, Outcome.CONTEXT_UNAWARE, Outcome.NON_FINITE)
_OUTCOME_COLORS = {
    Outcome.DEGRADED: "#84b9f3",
    Outcome.CONTEXT_UNAWARE: "#257de0",
    Outcome.NON_FINITE: "#0f4a96",
}


@dataclass(frozen=True)
class DecodedRun:
    register_name: str
    stuck_at_one: bool
    bit_index: int
    pe_x: int
    pe_y: int
    perplexity: float
    outcome: Outcome


@dataclass(frozen=True)
class Campaign:
    name: str
    model: str
    nrows: int
    ncols: int
    register_names: list[str]
    runs: list[DecodedRun]


def _classify(perplexity: float, model: str) -> Outcome:
    if not math.isfinite(perplexity):
        return Outcome.NON_FINITE
    if perplexity >= _UNIGRAM_PERPLEXITY[model]:
        return Outcome.CONTEXT_UNAWARE
    golden = _GOLDEN_PERPLEXITY[model]
    if abs(perplexity / golden - 1) <= _MASKED_TOLERANCE:
        return Outcome.MASKED
    return Outcome.DEGRADED


def _load_campaign(path: Path) -> Campaign:
    with zstd.open(path, "rt") as decompressed_file:
        saved = json.load(decompressed_file)

    fingerprint = saved["fingerprint"]
    metric_kind = fingerprint["children"]["reliability_metric"][0]["kind"]
    if metric_kind != "perplexity":
        raise ValueError(f"{path}: expected a perplexity campaign, got {metric_kind}")

    scalars = fingerprint["scalars"]
    model = fingerprint["children"]["bundle"][0]["scalars"]["model"]
    register_names = scalars["registers"].split(",")
    allowed_registers = {_REGISTERS_BY_NAME[name] for name in register_names}
    array = ArrayConfig(scalars["array_nrows"], scalars["array_ncols"], _DTYPE_BITS)
    register_name_by_kind = {kind: name for name, kind in _REGISTERS_BY_NAME.items()}

    runs = []
    for run in saved["runs"]:
        fault = Fault.from_id(run["fault_id"], array, allowed_registers)
        assert isinstance(fault, Fault.Register)
        # Non-finite scores are stored as strings like "Infinity" or "NaN".
        perplexity = float(run["score"])
        runs.append(
            DecodedRun(
                register_name=register_name_by_kind[fault.register],
                stuck_at_one=fault.stuck_at == StuckAtKind.One,
                bit_index=fault.bit_index,
                pe_x=fault.target.x,
                pe_y=fault.target.y,
                perplexity=perplexity,
                outcome=_classify(perplexity, model),
            )
        )

    return Campaign(
        name=path.name.removesuffix(".json.zst"),
        model=model,
        nrows=scalars["array_nrows"],
        ncols=scalars["array_ncols"],
        register_names=[
            name for name in _REGISTER_PLOT_ORDER if name in register_names
        ],
        runs=runs,
    )


def _style_axes(axes: Axes) -> None:
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(_TEXT_SECONDARY)
    axes.tick_params(colors=_TEXT_SECONDARY, labelcolor=_TEXT_PRIMARY, labelsize=8)
    axes.set_axisbelow(True)


def _shade_float_fields(axes: Axes, label_y: float) -> None:
    """Shade the exponent and sign bits and label all three fields."""
    axes.axvspan(
        _EXPONENT_BITS.start - 0.5,
        _EXPONENT_BITS.stop - 0.5,
        color=_FIELD_SHADE,
        zorder=0,
    )
    axes.axvspan(_SIGN_BIT - 0.5, _SIGN_BIT + 0.5, color=_GRID, zorder=0)
    label_transform = axes.get_xaxis_transform()
    for text, x in (
        ("mantissa", (_EXPONENT_BITS.start - 1) / 2),
        ("exponent", (_EXPONENT_BITS.start + _EXPONENT_BITS.stop - 1) / 2),
        ("sign", _SIGN_BIT),
    ):
        axes.text(
            x,
            label_y,
            text,
            transform=label_transform,
            ha="center",
            va="bottom",
            fontsize=7,
            color=_TEXT_SECONDARY,
        )


def _plot_bits(campaign: Campaign, output_path: Path) -> None:
    figure, all_axes = plt.subplots(
        1,
        len(campaign.register_names),
        figsize=(4.2 * len(campaign.register_names), 3.6),
        sharey=True,
        squeeze=False,
    )
    bit_indices = list(range(_DTYPE_BITS))

    for axes, register_name in zip(all_axes[0], campaign.register_names, strict=True):
        _style_axes(axes)
        _shade_float_fields(axes, label_y=1.01)
        axes.yaxis.grid(True, color=_GRID, linewidth=0.6)

        for stuck_at_one, direction in ((True, 1), (False, -1)):
            run_counts = Counter[int]()
            outcome_counts = Counter[tuple[int, Outcome]]()
            for run in campaign.runs:
                if (
                    run.register_name == register_name
                    and run.stuck_at_one == stuck_at_one
                ):
                    run_counts[run.bit_index] += 1
                    outcome_counts[(run.bit_index, run.outcome)] += 1

            stack_base = [0.0] * _DTYPE_BITS
            for outcome in _DRAWN_OUTCOMES:
                shares = [
                    outcome_counts[(bit, outcome)] / run_counts[bit]
                    if run_counts[bit]
                    else 0.0
                    for bit in bit_indices
                ]
                axes.bar(
                    bit_indices,
                    [direction * share for share in shares],
                    bottom=[direction * base for base in stack_base],
                    width=0.8,
                    color=_OUTCOME_COLORS[outcome],
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=2,
                )
                stack_base = [
                    base + share for base, share in zip(stack_base, shares, strict=True)
                ]

        axes.axhline(0, color=_TEXT_SECONDARY, linewidth=0.8, zorder=3)
        axes.set_xlim(-0.6, _DTYPE_BITS - 0.4)
        axes.set_ylim(-1, 1)
        axes.set_xticks(range(0, _DTYPE_BITS, 4))
        axes.set_xlabel("bit index", color=_TEXT_PRIMARY, fontsize=9)
        axes.set_title(
            register_name, color=_TEXT_PRIMARY, fontsize=10, loc="left", pad=14
        )

    first_axes = all_axes[0][0]
    first_axes.set_yticks([-1, -0.5, 0, 0.5, 1])
    first_axes.set_yticklabels(["100%", "50%", "0", "50%", "100%"])
    first_axes.set_ylabel(
        "share of runs\n↓ stuck-at-0     stuck-at-1 ↑",
        color=_TEXT_PRIMARY,
        fontsize=9,
    )

    figure.legend(
        handles=[
            Patch(color=_OUTCOME_COLORS[outcome], label=outcome.value)
            for outcome in _DRAWN_OUTCOMES
        ],
        loc="upper right",
        ncols=len(_DRAWN_OUTCOMES),
        frameon=False,
        fontsize=8,
        title="masked runs are the undrawn rest of each bar",
        title_fontsize=7,
    )
    figure.suptitle(
        f"{campaign.model}, {campaign.nrows}x{campaign.ncols} array, "
        f"{len(campaign.runs)} runs",
        x=0.01,
        ha="left",
        color=_TEXT_PRIMARY,
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def _plot_severity(campaign: Campaign, output_path: Path) -> None:
    golden = _GOLDEN_PERPLEXITY[campaign.model]
    unigram_ratio = _UNIGRAM_PERPLEXITY[campaign.model] / golden
    minimum_ratio = min(
        run.perplexity / golden
        for run in campaign.runs
        if math.isfinite(run.perplexity)
    )

    above_unigram_row = unigram_ratio * _ABOVE_UNIGRAM_ROW
    non_finite_row = unigram_ratio * _NON_FINITE_ROW

    def plotted_ratio(run: DecodedRun) -> float:
        if not math.isfinite(run.perplexity):
            return non_finite_row
        if run.perplexity >= _UNIGRAM_PERPLEXITY[campaign.model]:
            return above_unigram_row
        return run.perplexity / golden

    figure, all_axes = plt.subplots(
        1,
        len(campaign.register_names),
        figsize=(4.2 * len(campaign.register_names), 3.8),
        sharey=True,
        squeeze=False,
    )
    for axes, register_name in zip(all_axes[0], campaign.register_names, strict=True):
        _style_axes(axes)
        _shade_float_fields(axes, label_y=1.01)
        axes.set_yscale("log")
        axes.yaxis.grid(True, color=_GRID, linewidth=0.6, which="major")

        for stuck_at_one, offset, color, marker in (
            (True, 0.18, _STUCK_AT_ONE_COLOR, "^"),
            (False, -0.18, _STUCK_AT_ZERO_COLOR, "v"),
        ):
            selected_runs = [
                run
                for run in campaign.runs
                if run.register_name == register_name
                and run.stuck_at_one == stuck_at_one
            ]
            axes.scatter(
                [run.bit_index + offset for run in selected_runs],
                [plotted_ratio(run) for run in selected_runs],
                s=10,
                marker=marker,
                color=color,
                alpha=0.55,
                linewidths=0,
                zorder=2,
            )

        axes.axhline(
            unigram_ratio, color=_TEXT_PRIMARY, linewidth=0.8, linestyle="--", zorder=3
        )
        # The dashed unigram line separates the measured ratios from the
        # above-unigram row; this one separates that row from the non-finite one.
        axes.axhline(
            unigram_ratio * 10**0.5,
            color=_TEXT_SECONDARY,
            linewidth=0.6,
            zorder=3,
        )
        axes.set_xlim(-0.6, _DTYPE_BITS - 0.4)
        axes.set_ylim(min(minimum_ratio, 1) / 1.5, unigram_ratio * 10)
        axes.set_yticks(
            [
                mantissa * 10**exponent
                for exponent in range(math.floor(math.log10(unigram_ratio)) + 1)
                for mantissa in (1, 2, 5)
                if mantissa * 10**exponent < unigram_ratio
            ]
        )
        axes.yaxis.set_major_formatter(FuncFormatter(lambda ratio, _: f"{ratio:g}"))
        axes.yaxis.set_minor_locator(NullLocator())
        axes.set_xticks(range(0, _DTYPE_BITS, 4))
        axes.set_xlabel("bit index", color=_TEXT_PRIMARY, fontsize=9)
        axes.set_title(
            register_name, color=_TEXT_PRIMARY, fontsize=10, loc="left", pad=14
        )

    first_axes = all_axes[0][0]
    first_axes.set_ylabel("faulty / golden perplexity", color=_TEXT_PRIMARY, fontsize=9)
    for row, label in (
        (above_unigram_row, "\u2265 unigram"),
        (non_finite_row, "non-finite"),
    ):
        first_axes.text(
            -0.4,
            row,
            label,
            va="center",
            ha="left",
            fontsize=7,
            color=_TEXT_SECONDARY,
        )

    figure.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="^",
                linestyle="",
                color=_STUCK_AT_ONE_COLOR,
                label="stuck-at-1",
            ),
            Line2D(
                [],
                [],
                marker="v",
                linestyle="",
                color=_STUCK_AT_ZERO_COLOR,
                label="stuck-at-0",
            ),
        ],
        loc="upper right",
        ncols=2,
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(
        f"{campaign.model}, {campaign.nrows}x{campaign.ncols} array, "
        f"{len(campaign.runs)} runs",
        x=0.01,
        ha="left",
        color=_TEXT_PRIMARY,
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.92))
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} RESULTS_DIR OUTPUT_DIR")
    results_directory = Path(sys.argv[1])
    output_directory = Path(sys.argv[2])
    output_directory.mkdir(parents=True, exist_ok=True)

    for result_path in sorted(results_directory.glob("*.json.zst")):
        campaign = _load_campaign(result_path)
        _plot_bits(campaign, output_directory / f"{campaign.name}-bits.png")
        _plot_severity(campaign, output_directory / f"{campaign.name}-severity.png")
        print(f"plotted {campaign.name}")


if __name__ == "__main__":
    main()

"""Build an interactive viewer for systolic register fault spatial images.

An image is one bit index plus one stuck value. Its channels are the weight,
activation and accumulator registers, and its pixels are the processing
elements (PEs) of the array. One channel pixel is one fault id, so one run.

Reads result files and writes one self-contained HTML file. The page does
all the selection and pooling itself, so it needs no server:

    uv run --all-packages python scripts/systolic_image_viewer.py \\
        ~/Documents/systolic/results/gpt2-16x16.json.zst \\
        ~/Documents/systolic/results/images \\
        --output gpt2-16x16-images.html

Each path is a result file or a directory of them. The first file found sets
the fingerprint, and files with a different one are skipped with a warning.
Runs are deduplicated by fault id. Runs are deterministic, so two runs of the
same fault id with different scores are an error.

Rerun the script to pick up newly recorded runs. The page itself is in
`systolic_image_viewer.html`, next to this script.
"""

import argparse
import json
import logging
import math
from pathlib import Path

from systolic._rust import (
    ArrayConfig,
    Fault,
    PeRegisterKind,
    StuckAtKind,
)
from systolic.experiment import SavedResult
from systolic.fault import RegisterFaults

from faultforge import Fingerprint

# Hard-coded on purpose, like in `plot_systolic_faults.py`: the result files
# don't record them. Golden is the fault-free perplexity, unigram the
# perplexity of the target token frequencies of WikiText-2 raw test (seq 1024,
# stride 512).
GOLDEN_PERPLEXITY = {
    "openai-community/gpt2": 25.170,
    "HuggingFaceTB/SmolLM2-360M": 10.955,
    "Qwen/Qwen2.5-0.5B": 12.501,
}
UNIGRAM_PERPLEXITY = {
    "openai-community/gpt2": 1317.527,
    "HuggingFaceTB/SmolLM2-360M": 1057.214,
    "Qwen/Qwen2.5-0.5B": 1102.952,
}

# Runs within this relative distance of golden count as masked. Below it the
# differences are float rounding rather than a real effect.
MASKED_TOLERANCE = 0.005

# The page's channel order. The composite view draws them as red, green and
# blue in this order.
CHANNEL_ORDER = [
    PeRegisterKind.Weight,
    PeRegisterKind.Activation,
    PeRegisterKind.Accumulator,
]
CHANNEL_NAMES = ["weight", "activation", "accumulator"]

DTYPE_BITS = {"float32": 32}

TEMPLATE_PATH = Path(__file__).with_name("systolic_image_viewer.html")
# Replaced by the data in the template. It sits inside a
# `<script type="application/json">` element.
DATA_PLACEHOLDER = "__VIEWER_DATA__"

logger = logging.getLogger("systolic_image_viewer")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="result files or directories of result files",
    )
    parser.add_argument(
        "--output", "-o", type=Path, required=True, help="the HTML file to write"
    )
    arguments = parser.parse_args()

    result_paths = expand_result_paths(arguments.paths)
    if not result_paths:
        parser.error("no result files found")

    data = build_viewer_data(result_paths)

    template = TEMPLATE_PATH.read_text()
    assert template.count(DATA_PLACEHOLDER) == 1, (
        "Expected exactly one data placeholder"
    )
    # `</` would end the script element early. JSON allows escaping `/`.
    encoded_data = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    arguments.output.write_text(template.replace(DATA_PLACEHOLDER, encoded_data))
    logger.info("wrote %s", arguments.output)


def expand_result_paths(paths: list[Path]) -> list[Path]:
    """`paths` with each directory replaced by its result files, sorted by name.

    Order is kept otherwise, so the first given file comes first.
    """
    result_paths: list[Path] = []
    for path in paths:
        path = path.expanduser()
        if path.is_dir():
            result_paths.extend(
                sorted(
                    child
                    for child in path.iterdir()
                    if child.name.endswith((".json", ".json.zst"))
                )
            )
        else:
            result_paths.append(path)

    # A directory can contain a file that was also given explicitly.
    unique_paths: list[Path] = []
    seen_paths: set[Path] = set()
    for path in result_paths:
        if path.resolve() not in seen_paths:
            seen_paths.add(path.resolve())
            unique_paths.append(path)
    return unique_paths


def build_viewer_data(result_paths: list[Path]) -> dict[str, object]:
    """Merge the runs of `result_paths` into the page's data object."""
    reference_fingerprint: Fingerprint | None = None
    # Fault id to score.
    scores_by_fault_id: dict[int, float] = {}
    sources: list[dict[str, object]] = []

    for path in result_paths:
        result = SavedResult.load(path)
        if reference_fingerprint is None:
            reference_fingerprint = result.fingerprint
        elif result.fingerprint != reference_fingerprint:
            logger.warning(
                "skipping %s: its fingerprint differs from the first file's", path
            )
            continue

        new_run_count = 0
        for run in result.runs:
            existing_score = scores_by_fault_id.get(run.fault_id)
            if existing_score is None:
                scores_by_fault_id[run.fault_id] = run.score
                new_run_count += 1
            elif not same_score(existing_score, run.score):
                raise ValueError(
                    f"fault id {run.fault_id} has two different scores: "
                    f"{existing_score} and {run.score} (the second one in {path})"
                )
        sources.append(
            {"path": str(path), "runs": len(result.runs), "newRuns": new_run_count}
        )
        logger.info("%s: %d runs, %d new", path, len(result.runs), new_run_count)

    assert reference_fingerprint is not None, "Expected at least one result file"
    experiment_scalars = reference_fingerprint.scalars
    bundle_scalars = reference_fingerprint.children["bundle"][0].scalars
    model_name = str(bundle_scalars["model"])
    nrows = experiment_scalars["array_nrows"]
    ncols = experiment_scalars["array_ncols"]
    assert isinstance(nrows, int) and isinstance(ncols, int), (nrows, ncols)
    dtype_bits = DTYPE_BITS[str(bundle_scalars["dtype"])]

    fault_config = RegisterFaults()
    if experiment_scalars["registers"] != fault_config.fingerprint_scalar():
        raise ValueError(
            "the viewer needs results over all registers, "
            f"got {experiment_scalars['registers']!r}"
        )
    array = ArrayConfig(nrows, ncols, dtype_bits)

    runs = [
        encode_run(fault_id, score, fault_config, array)
        for fault_id, score in sorted(scores_by_fault_id.items())
    ]

    return {
        "model": model_name,
        "nrows": nrows,
        "ncols": ncols,
        "dtypeBits": dtype_bits,
        "goldenPerplexity": GOLDEN_PERPLEXITY[model_name],
        "unigramPerplexity": UNIGRAM_PERPLEXITY[model_name],
        "maskedTolerance": MASKED_TOLERANCE,
        "channelNames": CHANNEL_NAMES,
        "sources": sources,
        "runFields": ["faultId", "bit", "stuckAt", "channel", "row", "col", "score"],
        "runs": runs,
    }


def encode_run(
    fault_id: int, score: float, fault_config: RegisterFaults, array: ArrayConfig
) -> list[int | float | str]:
    """One run as a row of the page's `runFields`."""
    fault = fault_config.fault_from_id(fault_id, array)
    assert isinstance(fault, Fault.Register), fault
    return [
        fault_id,
        fault.bit_index,
        1 if fault.stuck_at == StuckAtKind.One else 0,
        CHANNEL_ORDER.index(fault.register),
        # In the array, x is the column and y the row, with (0, 0) top left.
        fault.target.y,
        fault.target.x,
        encode_score(score),
    ]


def encode_score(score: float) -> float | str:
    """`score` as JSON. JavaScript's `Number` parses the non-finite strings."""
    if math.isnan(score):
        return "NaN"
    if math.isinf(score):
        return "Infinity" if score > 0 else "-Infinity"
    return score


def same_score(first: float, second: float) -> bool:
    """Whether two scores are identical, counting NaN as equal to NaN."""
    return first == second or (math.isnan(first) and math.isnan(second))


if __name__ == "__main__":
    main()

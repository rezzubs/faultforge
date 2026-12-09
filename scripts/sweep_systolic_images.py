"""TEMPORARY: keep the Slurm queue fed with 16x16 spatial image recordings.

An image is one bit index plus one stuck value. Each image gets one result file,
a copy of the model's uniformly sampled base result, so its existing runs are
reused.
The `_draw_fault` override in the systolic experiment then records the image's
missing fault ids, one channel at a time, and raises once the image is complete.

Polls `squeue` and submits the next incomplete image (via `sbatch`) whenever
fewer than `--target` jobs of this sweep are pending or running. When a job
ends, its result file decides what happens next, not the job's state: a
complete image is done (its job shows as FAILED because of the raise), an
incomplete one is resubmitted if the job hit the time limit or a node failure
and resumes from its autosaved `--output`. Exits once every job has finished.

    uv run --all-packages scripts/sweep_systolic_images.py --model gpt2 --target 8

Each model has its own result directory and log. Sweeps of different models
can run at the same time, `--target` then caps their jobs together.

Use `--status` to see how many pixels each image has and `--dry-run` to see the
`sbatch` commands without submitting anything. Restarting is safe: images whose
job is still pending or running are adopted instead of resubmitted.
"""

import argparse
import getpass
import logging
import shlex
import shutil
import subprocess
import time
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from systolic._rust import ArrayConfig
from systolic.experiment import SavedResult, image_fault_ids
from systolic.fault import RegisterFaults

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path("~/Documents/systolic").expanduser()
RESULTS_ROOT = DATA_ROOT / "results"
LOGS_DIR = DATA_ROOT / "logs"

ARRAY = ArrayConfig(16, 16, 32)
FAULT_CONFIG = RegisterFaults()

# In priority order. Outcomes already vary within the groups of the first
# bits, so position matters there.
BITS: list[int] = [31, 25, 24, 23, 30, 29, 28, 27, 26, *range(22, -1, -1)]
STUCK_AT_VALUES: list[int] = [1, 0]

# Passed to every `sbatch` call. Jobs don't need to run continuously, so the
# short partition's sooner allocation beats its time limit.
SBATCH_ARGS: list[str] = [
    "--partition=short",
    "--gres=gpu:1",
    "--time=04:00:00",
    "--cpus-per-task=8",
    "--mem=16G",
    "--account=project_nextarc",
    # Models and datasets are loaded from the shared HuggingFace cache instead
    # of the Hub.
    "--export=ALL,HF_HUB_OFFLINE=1",
]

# Prefixed to the command each job runs. `--wrap` runs outside the chroot, so
# `/nix` (and with it `uv` and the venv's python) only exists after entering it.
JOB_WRAPPER: list[str] = [
    str(Path("~/.local/bin/nix-user-chroot").expanduser()),
    str(Path("~/.nix-chroot").expanduser()),
    "nix",
    "develop",
    str(REPO_ROOT),
    "--command",
]

# Together with the model's `--model` and `--model-revision`, must match the
# base result's fingerprint, except `--batch-size`, which isn't part of it. 8 is
# what every base result was recorded with, for GPT-2 it gives 71 batches.
RECORD_ARGS: list[str] = [
    "--dataset",
    "wikitext",
    "--sequence-length",
    "1024",
    "--stride",
    "512",
    "--batch-size",
    "8",
    "--array-rows",
    "16",
    "--array-cols",
    "16",
    "--evaluator",
    "lifted",
    "--reliability-metric",
    "perplexity",
    "--device",
    "cuda",
    # A run takes ~32 s, so a time limit loses at most a few runs.
    "--autosave",
    "120",
]

# Only jobs whose name starts with this prefix count towards `--target`.
JOB_PREFIX = "si-"

# Jobs ending in these states with an incomplete image are resubmitted. Other
# failures would most likely just happen again.
RESUBMIT_STATES = {"TIMEOUT", "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE"}
# An image is given up on after this many resubmits in a row that didn't add
# any pixels.
MAX_STALLED_RESUBMITS = 3
FINAL_STATES = RESUBMIT_STATES | {"COMPLETED", "FAILED", "OUT_OF_MEMORY", "CANCELLED"}

CHANNEL_NAMES = ["weight", "activation", "accumulator"]

logger = logging.getLogger("sweep")


@dataclass(frozen=True)
class Model:
    """A model to record images of, and where its results live."""

    # Prefixes the image's file and job names, e.g. "gpt2-16x16".
    name: str
    hub_id: str
    revision: str
    base_result: Path
    results_dir: Path

    @property
    def sweep_log(self) -> Path:
        return LOGS_DIR / f"sweep-images-{self.name}.log"


# Keyed by the `--model` choice. `check_base_result` makes sure each base
# result was recorded with the same hub id and revision.
MODELS: dict[str, Model] = {
    "gpt2": Model(
        name="gpt2-16x16",
        hub_id="openai-community/gpt2",
        revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        base_result=RESULTS_ROOT / "gpt2-16x16.json.zst",
        # NOTE: not in a subdirectory like the other models, because its images
        # were recorded before the sweep supported more than one model.
        results_dir=RESULTS_ROOT / "images",
    ),
    "smollm": Model(
        name="SmolLM2-360M-16x16",
        hub_id="HuggingFaceTB/SmolLM2-360M",
        revision="f8027fd0eaeea54caa13c31d31b9fdc459c38b49",
        base_result=RESULTS_ROOT / "SmolLM2-360M-16x16.json.zst",
        results_dir=RESULTS_ROOT / "images" / "SmolLM2-360M-16x16",
    ),
}


@dataclass(frozen=True)
class Image:
    model: Model
    bit_index: int
    stuck_at_value: int

    @property
    def name(self) -> str:
        return f"{self.model.name}-b{self.bit_index}-s{self.stuck_at_value}"

    @property
    def job_name(self) -> str:
        return JOB_PREFIX + self.name

    @property
    def output_path(self) -> Path:
        return self.model.results_dir / f"{self.name}.json.zst"


@cache
def fault_ids(image: Image) -> list[int]:
    return image_fault_ids(image.bit_index, image.stuck_at_value, FAULT_CONFIG, ARRAY)


def check_base_result(model: Model) -> None:
    """Raise if `model.base_result` wasn't recorded with `model`'s weights."""
    bundle_scalars = (
        SavedResult.load(model.base_result).fingerprint.children["bundle"][0].scalars
    )
    recorded = (bundle_scalars["model"], bundle_scalars["model_revision"])
    if recorded != (model.hub_id, model.revision):
        raise ValueError(
            f"{model.base_result} was recorded with {recorded}, "
            f"expected {(model.hub_id, model.revision)}"
        )


def missing_ids(image: Image) -> list[int] | None:
    """The image's fault ids without a result, `None` if checking failed.

    An image without a result file yet is checked against its model's base
    result, which its file starts as.
    """
    path = image.output_path if image.output_path.exists() else image.model.base_result
    try:
        recorded_ids = {run.fault_id for run in SavedResult.load(path).runs}
    except Exception:
        logger.exception(f"Failed to load {path}")
        return None
    return [fault_id for fault_id in fault_ids(image) if fault_id not in recorded_ids]


def describe(image: Image, missing: list[int] | None) -> str:
    if missing is None:
        return "unknown"
    missing_set = set(missing)
    ids = fault_ids(image)
    channel_size = len(ids) // len(CHANNEL_NAMES)
    channels = []
    for index, channel_name in enumerate(CHANNEL_NAMES):
        channel_ids = ids[index * channel_size : (index + 1) * channel_size]
        recorded = sum(fault_id not in missing_set for fault_id in channel_ids)
        channels.append(f"{channel_name} {recorded}/{channel_size}")
    return ", ".join(channels)


def record_command(image: Image) -> list[str]:
    return [
        *JOB_WRAPPER,
        "uv",
        "run",
        # Use the environment synced at startup so source edits during the
        # sweep don't make concurrent jobs rebuild the Rust extension.
        "--no-sync",
        "--all-packages",
        "--directory",
        str(REPO_ROOT),
        "systolic",
        "record",
        "--model",
        image.model.hub_id,
        "--model-revision",
        image.model.revision,
        *RECORD_ARGS,
        "--output",
        str(image.output_path),
    ]


def sbatch_command(image: Image) -> list[str]:
    environment = (
        f"SYSTOLIC_IMAGE_BIT={image.bit_index}",
        f"SYSTOLIC_IMAGE_STUCK_AT={image.stuck_at_value}",
    )
    return [
        "sbatch",
        "--parsable",
        f"--job-name={image.job_name}",
        f"--output={LOGS_DIR / f'{image.name}-%j.out'}",
        # The cluster's epilog writes `slurm-<id>.stat` and DCGM GPU stats into
        # the job's working directory; keep them next to the logs.
        f"--chdir={LOGS_DIR}",
        *SBATCH_ARGS,
        f"--wrap=env {shlex.join(environment)} {shlex.join(record_command(image))}",
    ]


def active_jobs(user: str) -> dict[str, str] | None:
    """This sweep's pending or running jobs as id -> name, `None` if `squeue` failed."""
    result = subprocess.run(
        ["squeue", "-h", "-u", user, "-t", "PENDING,RUNNING", "-o", "%i %500j"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.warning(f"squeue failed: {result.stderr.strip()}")
        return None
    jobs: dict[str, str] = {}
    for line in result.stdout.splitlines():
        job_id, _, name = line.strip().partition(" ")
        if name.startswith(JOB_PREFIX):
            jobs[job_id] = name
    return jobs


def job_states(job_ids: list[str]) -> dict[str, str] | None:
    """The state of each job according to `sacct`, `None` if it failed.

    Jobs `sacct` doesn't know about yet are missing from the result.
    """
    result = subprocess.run(
        ["sacct", "-n", "-X", "-P", "-o", "JobID,State", "-j", ",".join(job_ids)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        logger.warning(f"sacct failed: {result.stderr.strip()}")
        return None
    states: dict[str, str] = {}
    for line in result.stdout.splitlines():
        job_id, _, state = line.strip().partition("|")
        # e.g. "CANCELLED by 1234"
        states[job_id] = state.split(" ", 1)[0]
    return states


def submit(image: Image) -> str | None:
    """Submit a job for the image and return its id, `None` on failure."""
    if not image.output_path.exists():
        shutil.copyfile(image.model.base_result, image.output_path)
        logger.info(f"Copied {image.model.base_result} to {image.output_path}")
    result = subprocess.run(
        sbatch_command(image), check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        logger.warning(f"sbatch failed for {image.job_name}: {result.stderr.strip()}")
        return None
    # `--parsable` prints "<id>" or "<id>;<cluster>".
    job_id = result.stdout.strip().split(";", 1)[0]
    logger.info(f"Submitted {image.job_name} as job {job_id}")
    return job_id


def run(images: list[Image], target: int, interval: float) -> None:
    user = getpass.getuser()
    by_job_name = {image.job_name: image for image in images}
    done: set[Image] = set()
    # The missing pixel count of each image when it was last checked.
    missing_counts: dict[Image, int] = {}
    remaining: list[Image] = []
    for image in images:
        missing = missing_ids(image)
        if missing == []:
            logger.info(f"Skipping {image.job_name}: complete")
            done.add(image)
            continue
        if missing is not None:
            missing_counts[image] = len(missing)
        remaining.append(image)

    # Submitted jobs that haven't reached a final state yet, by job id.
    tracked: dict[str, Image] = {}
    stalls: Counter[Image] = Counter()
    submitted = 0
    while True:
        active = active_jobs(user)
        if active is None:
            time.sleep(interval)
            continue

        # Also adopts jobs submitted by an earlier invocation of this script.
        for job_id, job_name in active.items():
            if job_name in by_job_name and job_id not in tracked:
                logger.info(f"Adopted job {job_id} ({job_name})")
                tracked[job_id] = by_job_name[job_name]
        active_names = set(active.values())
        remaining = [image for image in remaining if image.job_name not in active_names]

        left = [job_id for job_id in tracked if job_id not in active]
        states = (job_states(left) if left else None) or {}
        for job_id in left:
            state = states.get(job_id)
            if state not in FINAL_STATES:
                continue
            image = tracked.pop(job_id)
            missing = missing_ids(image)
            summary = describe(image, missing)
            if missing == []:
                logger.info(
                    f"Job {job_id} ({image.job_name}) ended with {state}: complete"
                )
                done.add(image)
                continue
            if state not in RESUBMIT_STATES:
                logger.error(
                    f"Job {job_id} ({image.job_name}) ended with {state} before "
                    f"the image was complete, not resubmitting: {summary}"
                )
                continue

            # Without a count to compare, assume the job made progress.
            previous = missing_counts.get(image)
            if missing is not None:
                missing_counts[image] = len(missing)
            if missing is None or previous is None or len(missing) < previous:
                stalls[image] = 0
            else:
                stalls[image] += 1
            if stalls[image] > MAX_STALLED_RESUBMITS:
                logger.error(
                    f"Job {job_id} ({image.job_name}) ended with {state} without "
                    f"adding pixels {stalls[image]} times in a row, not "
                    f"resubmitting: {summary}"
                )
                continue
            logger.info(
                f"Job {job_id} ({image.job_name}) ended with {state}, resubmitting: {summary}"
            )
            remaining.insert(0, image)

        count = len(active)
        while remaining and count < target:
            job_id = submit(remaining[0])
            if job_id is None:
                break
            tracked[job_id] = remaining.pop(0)
            submitted += 1
            count += 1

        logger.info(
            f"{count} active, {submitted} submitted, {len(remaining)} remaining, "
            f"{len(done)}/{len(images)} done"
        )
        if not remaining and not tracked:
            logger.info("All jobs finished")
            return

        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        required=True,
        help="The model to record images of.",
    )
    parser.add_argument(
        "--target",
        type=int,
        help="Keep at least this many sweep jobs pending or running.",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=60.0,
        help="Seconds between squeue polls (default: %(default)s).",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Print how many pixels each image has and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the sbatch commands of incomplete images and exit without "
        "submitting.",
    )
    parser.add_argument(
        "--bits",
        type=int,
        nargs="+",
        metavar="BIT",
        help="Only record images of these bit indices, in the given order.",
    )
    args = parser.parse_args()

    log_format = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    console = logging.StreamHandler()
    console.setFormatter(log_format)
    logging.basicConfig(level=logging.INFO, handlers=[console])

    # NOTE: de-duplicated, a repeated bit would otherwise get two concurrent
    # jobs writing the same result file.
    bits = list(dict.fromkeys(args.bits if args.bits is not None else BITS))
    assert sorted(BITS) == list(range(32)), BITS
    if any(not 0 <= bit < 32 for bit in bits):
        parser.error("Bit indices must be in 0..31")
    model = MODELS[args.model]
    check_base_result(model)
    images = [
        Image(model, bit_index, stuck_at_value)
        for bit_index in bits
        for stuck_at_value in STUCK_AT_VALUES
    ]

    if args.status:
        for image in images:
            print(f"{image.job_name}: {describe(image, missing_ids(image))}")
        return

    if args.dry_run:
        for image in images:
            missing = missing_ids(image)
            if missing == []:
                print(f"# {image.job_name}: complete")
            else:
                print(shlex.join(sbatch_command(image)))
        return

    if args.target is None or args.target < 1:
        parser.error("--target must be a positive integer")

    model.results_dir.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    # Only the sweep itself logs to the file, so `--status` and friends don't
    # clutter it.
    log_file = logging.FileHandler(model.sweep_log)
    log_file.setFormatter(log_format)
    logging.getLogger().addHandler(log_file)
    logger.info(f"Logging to {model.sweep_log}")

    # NOTE: log crashes too, so the file explains why a background sweep
    # stopped.
    try:
        logger.info(f"Syncing the environment in {REPO_ROOT}")
        subprocess.run(["uv", "sync", "--all-packages"], cwd=REPO_ROOT, check=True)
        logger.info(f"{model.name}: {len(images)} images, target {args.target}")
        run(images, args.target, args.interval)
    except KeyboardInterrupt:
        logger.info("Interrupted")
        raise
    except Exception:
        logger.exception("Sweep crashed")
        raise


if __name__ == "__main__":
    main()

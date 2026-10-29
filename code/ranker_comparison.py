import csv
import logging
import math
import random
import sys
from pathlib import Path

import numpy as np

from expf.datasets import read_jsonl

logger = logging.getLogger(__name__)

TARGET_SRR = 0.90
PRIMARY_K = 5
FOCAL_LINKERS = ("clef.choice", "clef_flash.choice")
N_RESAMPLES = 10_000
CONFIDENCE = 0.95
SEED = 0
CURVE_TOLERANCE = 1e-6


def coverage_curve(
    ranking: list[tuple[str, float]], gold: list[str], pool_size: int
) -> list[float]:
    """Probability that the top k holds every gold table, for k = 1..pool_size.

    Tied candidates are taken in a uniformly random order, so the value is
    exact: at a cut that falls inside a tie group of m candidates, r of which
    the top k takes, the h gold tables in that group all make it with
    probability C(m - h, r - h) / C(m, r).

    Args:
        ranking: Every candidate with its score; higher is better. Empty when
            the linker returned nothing (a refusal), which misses at every k.
        gold: The gold table ids.
        pool_size: The number of candidates, the largest k.

    Returns:
        One probability per k, from k = 1 to pool_size.

    Example:
        >>> coverage_curve([("a", 0.5), ("b", 0.5), ("c", 0.1)], ["a"], 3)
        [0.5, 1.0, 1.0]
    """
    scores = dict(ranking)
    if not ranking or any(table not in scores for table in gold):
        return [0.0] * pool_size
    ordered = sorted(scores.values(), reverse=True)
    gold_scores = [scores[table] for table in gold]
    curve = []
    for k in range(1, pool_size + 1):
        cut = ordered[min(k, len(ordered)) - 1]
        above = sum(score > cut for score in ordered)
        tied = sum(score == cut for score in ordered)
        taken = min(k, len(ordered)) - above
        if any(score < cut for score in gold_scores):
            curve.append(0.0)
            continue
        gold_tied = sum(score == cut for score in gold_scores)
        if gold_tied > taken:
            curve.append(0.0)
            continue
        curve.append(
            math.comb(tied - gold_tied, taken - gold_tied) / math.comb(tied, taken)
        )
    return curve


def k_at_target(srr: np.ndarray, target: float = TARGET_SRR) -> np.ndarray:
    """Smallest k whose SRR@k reaches the target, along the last axis.

    Args:
        srr: SRR@k for k = 1..K in the last axis.
        target: The SRR to reach.

    Returns:
        The smallest k per row, or NaN where no k reaches the target.
    """
    reached = srr >= target - 1e-12
    first = np.argmax(reached, axis=-1).astype(float) + 1
    return np.where(reached.any(axis=-1), first, np.nan)


def resample_counts(n_items: int, n_resamples: int, seed: int) -> np.ndarray:
    """How often each item is drawn in each bootstrap resample.

    The draws repeat those of `expf.evaluation.paired_bootstrap` over items
    sorted by id: `random.Random(seed).choices` of n items, once per resample.

    Args:
        n_items: How many items each resample draws.
        n_resamples: How many resamples to draw.
        seed: The seed of the draws.

    Returns:
        An (n_resamples, n_items) array of draw counts.
    """
    rng = random.Random(seed)
    counts = np.zeros((n_resamples, n_items), dtype=np.int32)
    for row in counts:
        np.add.at(row, rng.choices(range(n_items), k=n_items), 1)
    return counts


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    """The percentile interval of resampled statistics, ignoring NaN.

    Args:
        values: One statistic per resample.

    Returns:
        The lower and upper bounds at `CONFIDENCE`.
    """
    tail = (1 - CONFIDENCE) / 2
    low, high = np.nanquantile(values, [tail, 1 - tail])
    return float(low), float(high)


def load_hits(run_dir: Path, questions: list[dict], max_k: int) -> np.ndarray:
    """The coverage curve of every question of one run, padded to max_k.

    Args:
        run_dir: The run's directory, with its `results.jsonl`.
        questions: The evaluation questions, sorted by id.
        max_k: The largest pool of the test set.

    Returns:
        A (questions, max_k) array; beyond a question's pool the value stays
        at its full-pool coverage.

    Raises:
        ValueError: If the run does not hold exactly the evaluation questions.
    """
    rankings = {}
    for row in read_jsonl(run_dir / "results.jsonl"):
        output = row.get("output") or {}
        rankings[row["task_id"]] = [tuple(pair) for pair in output.get("ranking", [])]
    ids = [question["id"] for question in questions]
    if sorted(rankings) != ids:
        raise ValueError(f"{run_dir.name} does not hold the evaluation questions.")
    hits = np.zeros((len(questions), max_k))
    for index, question in enumerate(questions):
        curve = coverage_curve(
            rankings[question["id"]], question["gold_tables"], len(question["pool"])
        )
        hits[index, : len(curve)] = curve
        hits[index, len(curve) :] = curve[-1]
    return hits


def read_run_ids(curves_path: Path) -> dict[tuple[str, str], str]:
    """The run behind every ranker curve of `results/rq5_curves.csv`.

    Args:
        curves_path: The RQ5 curves file.

    Returns:
        The run id per (linker, test set); generative sets are left out.
    """
    with curves_path.open(encoding="utf-8") as handle:
        return {
            (row["linker"], row["source"]): row["run_id"]
            for row in csv.DictReader(handle)
            if row["k"].isdigit()
        }


def read_curve(curves_path: Path, linker: str, source: str) -> np.ndarray:
    """The published SRR@k curve of one ranker on one test set.

    Args:
        curves_path: The RQ5 curves file.
        linker: The ranker's name in the file.
        source: The test set's name in the file.

    Returns:
        SRR@k for k = 1..pool size.
    """
    with curves_path.open(encoding="utf-8") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["linker"] == linker
            and row["source"] == source
            and row["k"].isdigit()
        ]
    return np.array(
        [float(row["srr_at_k"]) for row in sorted(rows, key=lambda r: int(r["k"]))]
    )


def compare_source(
    source: str, root: Path, run_ids: dict[tuple[str, str], str]
) -> list[dict[str, str | float | int]]:
    """Paired comparisons of the focal Choice readouts with every other ranker.

    Each statistic comes with a paired percentile bootstrap interval over
    questions, always focal minus other: the tables kept for SRR >= TARGET_SRR,
    SRR at the focal ranker's own k for that target, and SRR at PRIMARY_K.

    Args:
        source: The test set.
        root: The experiment's root, with `data/` and `runs/`.
        run_ids: The run per (linker, test set).

    Returns:
        One row per focal ranker, other ranker and statistic.

    Raises:
        ValueError: If a recomputed curve departs from the published one.
    """
    questions = sorted(
        (
            q
            for q in read_jsonl(root / "data" / source / "questions.jsonl")
            if q["split"] == "evaluation"
        ),
        key=lambda question: question["id"],
    )
    max_k = max(len(question["pool"]) for question in questions)
    linkers = sorted(linker for linker, name in run_ids if name == source)
    hits = {}
    curves_path = root / "results" / "rq5_curves.csv"
    for linker in linkers:
        hits[linker] = load_hits(
            root / "runs" / run_ids[linker, source], questions, max_k
        )
        published = read_curve(curves_path, linker, source)
        recomputed = hits[linker].mean(axis=0)[: len(published)]
        gap = float(np.max(np.abs(recomputed - published)))
        if gap > CURVE_TOLERANCE:
            raise ValueError(f"{linker} on {source}: curve departs by {gap:.2e}.")
    logger.info("%s: %d curves match the published ones", source, len(linkers))

    counts = resample_counts(len(questions), N_RESAMPLES, SEED)
    resampled_srr = {
        linker: counts @ hits[linker] / len(questions) for linker in linkers
    }
    rows = []
    for focal in FOCAL_LINKERS:
        focal_k = int(k_at_target(hits[focal].mean(axis=0)))
        for other in linkers:
            if other == focal:
                continue
            k_diff = k_at_target(resampled_srr[focal]) - k_at_target(
                resampled_srr[other]
            )
            observed_k = (
                k_at_target(hits[focal].mean(axis=0)),
                k_at_target(hits[other].mean(axis=0)),
            )
            statistics = [("k_at_srr_90", observed_k, k_diff)]
            for k in sorted({focal_k, PRIMARY_K}):
                statistics.append(
                    (
                        f"srr_at_{k}",
                        (hits[focal][:, k - 1].mean(), hits[other][:, k - 1].mean()),
                        resampled_srr[focal][:, k - 1] - resampled_srr[other][:, k - 1],
                    )
                )
            for metric, observed, resampled in statistics:
                low, high = percentile_interval(resampled)
                rows.append(
                    {
                        "source": source,
                        "metric": metric,
                        "focal": focal,
                        "other": other,
                        "focal_value": float(observed[0]),
                        "other_value": float(observed[1]),
                        "difference": float(observed[0] - observed[1]),
                        "ci_low": low,
                        "ci_high": high,
                        "n": len(questions),
                        "focal_run_id": run_ids[focal, source],
                        "other_run_id": run_ids[other, source],
                    }
                )
    return rows


def main(root: Path) -> None:
    """Write `results/ranker_comparison.csv` for the four test sets.

    Args:
        root: The experiment's root, with `data/`, `runs/` and `results/`.
    """
    run_ids = read_run_ids(root / "results" / "rq5_curves.csv")
    rows = []
    for source in ("bird", "beaver", "spider2_sqlite", "archer"):
        rows.extend(compare_source(source, root, run_ids))
    out = root / "results" / "ranker_comparison.csv"
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Wrote %d rows to %s", len(rows), out)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("."))

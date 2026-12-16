import hashlib
import io
import logging
import re
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from whence.aggregator import HorizonAggregator
from whence.cycle import EarlyStopping, split
from whence.esa_adb import Annotations, EsaAdbDataset, row_at
from whence.events import Window

if TYPE_CHECKING:
    from collections.abc import Iterator
    from datetime import datetime

    from whence.admission import Admission
    from whence.config import ArmConfig, Config
    from whence.esa_adb import Sample, Scaler
    from whence.model import Model, OnlineModel
    from whence.stream import Stream
    from whence.thresholding import Thresholder

ANOMALY = 1.0
RARE_EVENT = 2.0
LEARNED = {True: "update kept", False: "update rejected", None: "nothing learned"}
# For ESA-ADB there are cases where rare events are or are not considered anomalies.
# Albeit I'd treat them as such, it is beneficial for comparisons.
SELECTIONS = {"": ("Anomaly",), "_RARE": ("Anomaly", "Rare Event")}
BETA = 0.5  # For F_{0.5} metric computation
# seconds spent scoring, detecting changes (admission) and learning, then the peak
# memory: resident above the stream's start, and allocated by torch on the GPU
COSTS = ("SCORE_S", "DETECT_S", "UPDATE_S", "PEAK_RSS_MB", "PEAK_GPU_MB")
MATRIX = ("VUS_PR", "EW_F05")  # the metrics of the results matrix

logger = logging.getLogger(__name__)


@dataclass
class Result:
    errors: np.ndarray
    labels: np.ndarray  # (timesteps,) True where any target channel is anomalous
    rare: np.ndarray  # (timesteps,) True where any target channel has a rare event
    refits: list[tuple[int, bool]]  # (step, kept)
    # per batch: the rows scored by its end, then COSTS so far (NaN: no GPU)
    costs: np.ndarray  # (batches, 1 + len(COSTS))
    # per concept the strategy learned from, in order: its first and last scored
    # row, and the file of the model right after (None: no snapshots asked for)
    tasks: list[tuple[int, int, Path | None]]

    @property
    def adapted_at(self) -> list[int]:
        return [step for step, kept in self.refits if kept]

    @property
    def rejected_at(self) -> list[int]:
        return [step for step, kept in self.refits if not kept]

    def scores(self) -> np.ndarray:
        """Per row anomaly score: the largest error over channels."""
        # largest channels may dominate tho, by having errors with highest scale.
        return self.errors.max(axis=1)


class _Costs:
    """Time and memory one arm spends on its stream, recorded after each batch.

    Memory counts from the start of the stream, so the harness's result arrays
    (allocated before it) and the arm's process start-up are left out; the stream's
    read buffers, the same for every arm, are in.
    """

    def __init__(self, device: str) -> None:
        self._device = device
        self._cuda = device.startswith("cuda")
        self._seconds = dict.fromkeys(COSTS[:3], 0.0)
        self._records: list[tuple[float, ...]] = []
        if not self._reset():
            logger.warning("cannot reset the peak RSS: PEAK_RSS_MB misses until it")
        self._base = _peak_rss_mb()
        self._peaks = self._current()  # the RSS and GPU peaks before the last reset

    @contextmanager
    def timed(self, key: str) -> Iterator[None]:
        start = self._now()
        yield
        self._seconds[key] += self._now() - start

    @contextmanager
    def untracked(self) -> Iterator[None]:
        """Leave the block out of the costs: the evaluation's, not the arm's."""
        self._peaks = np.fmax(self._peaks, self._current())
        yield
        self._reset()

    def record(self, rows: int) -> None:
        rss, gpu = np.fmax(self._peaks, self._current())
        self._records.append((rows, *self._seconds.values(), rss - self._base, gpu))

    def array(self) -> np.ndarray:
        return np.array(self._records)

    def _now(self) -> float:
        if self._cuda:  # queued GPU work belongs to the call that queued it
            torch.cuda.synchronize(self._device)
        return time.perf_counter()

    def _current(self) -> np.ndarray:
        """The RSS and GPU (NaN: none) peaks since the last reset, in MB."""
        gpu = torch.cuda.max_memory_allocated(self._device) if self._cuda else np.nan
        return np.array([_peak_rss_mb(), gpu / 2**20])

    def _reset(self) -> bool:
        """Start the peaks afresh; False if the RSS one cannot be."""
        if self._cuda:
            torch.cuda.reset_peak_memory_stats(self._device)
        # ponytail: Linux-only (/proc); "5" resets the peak RSS to the current one
        try:
            Path("/proc/self/clear_refs").write_text("5")
        except OSError:
            return False
        return True


def _peak_rss_mb() -> float:
    status = Path("/proc/self/status").read_text()
    return int(re.search(r"VmHWM:\s+(\d+) kB", status)[1]) / 1024


def device_name(device: str) -> str:
    """The GPU model for a CUDA device, else `device` as given."""
    return torch.cuda.get_device_name(device) if device.startswith("cuda") else device


def build_model(config: Config) -> Model | OnlineModel:
    return config.model.build(config.data.columns, config.device)


def initial_training(config: Config, seed: int) -> tuple[Model | OnlineModel, Scaler]:
    """Fits the scaler on the rows before `until`, then trains on them."""
    cols = config.data.columns
    training = config.training

    torch.manual_seed(seed)  # weight init draws from the global generator
    model = build_model(config)
    until = row_at(config.data.path, training.until)
    raw = torch.cat(list(EsaAdbDataset(config.data.path, cols=cols, rows=slice(until))))
    scaler = config.data.scaling.build().fit(raw[:, : len(cols.features)].numpy())
    dataset = EsaAdbDataset(
        config.data.path,
        cols=cols,
        rows=slice(until),
        scaler=scaler,
    )
    samples = dataset.stream(config.model.sample_len, limit=config.limit)
    logger.info(
        "initial training on %d windows before %s",
        len(samples),
        training.until,
    )
    windows = [
        Window(i, sample.data, sample.labels)
        for i, sample in enumerate(tqdm(samples, desc="initial training", unit="step"))
    ]
    if config.model.online:  # nothing held out: it goes on from the last row
        model.fit(torch.stack([w.data for w in windows]))
        return model, scaler
    train, validation = split(windows, training.val_fraction)
    train_data = torch.stack([w.data for w in train])
    fit = EarlyStopping(
        max_epochs=training.max_epochs,
        patience=training.patience,
        delta=training.delta,
        desc="initial early stopping",
    )
    fit(model, lambda: train_data, torch.stack([w.data for w in validation]))
    return model, scaler


def run_arm(  # noqa: PLR0913 - keyword-only
    config: Config,
    arm: ArmConfig,
    initial: Path,
    scaler: Scaler,
    *,
    seed: int,
    desc: str,
    end: datetime | None = None,
    snapshots: Path | None = None,
) -> Result:
    """Streams every row from `until` past one arm, scoring those before `end` (all
    of them if None). Each window is scored by its strategy, then offered to the
    arm's admission rule with its score; once the labels of a concept it handed
    over have arrived (`label_delay`), the strategy learns from it before the next
    window is scored. With `snapshots`, the model after each concept is saved there,
    unless it is the same as the last one saved.
    """
    samples = _stream(config, scaler, end)
    # preallocated: a list of per-row arrays costs ~800 B/row, 12 GB on Mission 1;
    # filled now, so their memory is in place before _Costs starts counting
    n_channels = len(config.data.columns.channels)
    errors = np.full((len(samples), n_channels), np.nan, np.float32)
    labels = np.full(len(samples), fill_value=False)
    rare = np.full(len(samples), fill_value=False)
    costs = _Costs(config.device)

    torch.manual_seed(seed)
    model = build_model(config)
    model.load(initial)
    strategy = arm.strategy.build(model)
    admission = arm.admission.build() if arm.admission else None
    refits: list[tuple[int, bool]] = []
    tasks: list[tuple[int, int, Path | None]] = []
    saved: tuple[str, Path] | None = None  # the last snapshot's digest and file
    n_scored = config.model.n_scored
    aggregator = HorizonAggregator(
        horizon=n_scored,
        n_targets=n_channels,
        method=config.model.aggregation,
    )

    waiting: deque[list[Window]] = deque()  # concepts whose labels have not arrived
    logger.info(
        "arm %s: %d windows from %s; model %s; strategy %s; admission %s",
        desc,
        len(samples),
        config.training.until,
        config.model,
        arm.strategy,
        arm.admission,
    )
    scored = 0  # rows scored so far

    windows = enumerate(tqdm(samples, desc=desc, unit="step"))
    # Windows after a concept were scored by the model before it learned, so they
    # are scored again: learning reaches the very next window, whatever the batch
    # size.
    stale: list[tuple[int, Sample]] = []
    while batch := stale + list(
        islice(windows, config.score_batch_size - len(stale)),
    ):
        with costs.timed("SCORE_S"):
            sample_errors = strategy.predict(_windows(batch, config.device))
        scores = aggregator.peek(sample_errors).max(dim=1).values  # as Result.scores
        with costs.timed("DETECT_S"):
            n, concept = (
                _offer(admission, batch, scores.tolist(), waiting, config.label_delay)
                if admission
                else (len(batch), None)
            )
        rows = slice(scored, scored + n)
        errors[rows] = aggregator.push(sample_errors[:n]).numpy()
        first_scored = torch.stack([s.labels[-n_scored] for _, s in batch[:n]])
        labels[rows] = (first_scored == ANOMALY).any(dim=1).numpy()
        rare[rows] = (first_scored == RARE_EVENT).any(dim=1).numpy()
        scored = rows.stop
        stale = batch[n:]
        if concept is not None:
            step = batch[n - 1][0]
            logger.info(
                "arm %s, step %d: learning from %d windows",
                desc,
                step,
                len(concept),
            )
            with costs.timed("UPDATE_S"):
                kept = strategy.learn(concept)
            logger.info("arm %s, step %d: %s", desc, step, LEARNED[kept])
            if kept is not None:
                refits.append((step, kept))
            if snapshots is not None:
                with costs.untracked():
                    saved = _snapshot(model, snapshots / f"{len(tasks)}.pt", saved)
            snapshot = saved[1] if saved else None
            tasks.append((concept[0].step, concept[-1].step, snapshot))
        costs.record(scored)

    assert scored == len(samples), f"stream yielded {scored} of {len(samples)} windows"
    return Result(errors, labels, rare, refits, costs.array(), tasks)


def _snapshot(
    model: Model,
    path: Path,
    last: tuple[str, Path] | None,
) -> tuple[str, Path]:
    """Save the model to `path`, unless its state is `last`'s (e.g. an update was
    rejected); the state's digest and the file it is in.
    """
    # a digest, not a copy: holding the state would count towards later peaks
    buffer = io.BytesIO()
    torch.save(model.state(), buffer)
    digest = hashlib.sha256(buffer.getbuffer()).hexdigest()
    if last is not None and digest == last[0]:
        return last
    path.parent.mkdir(exist_ok=True)
    model.save(path)
    return digest, path


def _windows(batch: list[tuple[int, Sample]], device: str) -> torch.Tensor:
    """Stack consecutive windows by moving the rows they span to `device`."""
    first = batch[0][1].data
    rows = torch.cat([first, *(s.data[-1:] for _, s in batch[1:])])
    return rows.to(device).unfold(0, len(first), 1).transpose(1, 2)


def _offer(
    admission: Admission,
    batch: list[tuple[int, Sample]],
    scores: list[float],
    waiting: deque[list[Window]],
    label_delay: int,
) -> tuple[int, list[Window] | None]:
    """Offer the windows in order, up to the first at which a concept is learnable.

    Concepts the admission completes join `waiting`; the oldest is learnable once
    the stream is `label_delay` rows past its last row. Returns how many windows
    were offered, and that concept.
    """
    for n, ((step, sample), score) in enumerate(zip(batch, scores, strict=True), 1):
        window = Window(step, sample.data, sample.labels)
        concept = admission.offer(window, score)
        if concept is not None:
            waiting.append(concept)
        if waiting and waiting[0][-1].last_row + label_delay <= window.last_row:
            return n, waiting.popleft()
    return len(batch), None


def _stream(config: Config, scaler: Scaler, end: datetime | None) -> Stream[Sample]:
    spec = config.model
    path = config.data.path
    until = row_at(path, config.training.until)
    # window j scores row `until` + j first and reaches n_scored - 1 rows past it,
    # so the last window read scores the row before `end`
    stop = None if end is None else row_at(path, end) + spec.n_scored - 1
    rows = slice(until - (spec.sample_len - spec.n_scored), stop)
    cols = config.data.columns
    dataset = EsaAdbDataset(path, cols=cols, rows=rows, scaler=scaler)
    return dataset.stream(spec.sample_len, limit=config.limit)


def report(
    result: Result,
    periods: dict[str, slice],
    *,
    annotations: Annotations,  # in scored rows
    thresholder: Thresholder,
    vus_buffer: int,
) -> dict[str, dict[str, float]]:
    """Metrics of each period (a slice of the scored rows) by its name; periods
    without rows are left out. The event-wise ones count the rows `thresholder`
    detects, over the whole stream at once; VUS averages over the buffer lengths
    0..vus_buffer.
    """
    n = len(result.labels)
    detected = thresholder.detect(result.errors)
    return {
        name: _metrics(result, detected, annotations, rows, vus_buffer)
        for name, rows in periods.items()
        if len(range(n)[rows])
    }


def _metrics(
    result: Result,
    detected: np.ndarray,
    annotations: Annotations,
    rows: slice,
    vus_buffer: int,
) -> dict[str, float]:
    span = range(len(result.labels))[rows]
    anomalous = result.labels[rows]
    # a refit at step k follows the window that scores row k
    kept = [kept for step, kept in result.refits if step in span]
    metrics = {
        "timesteps": len(span),
        "anomalous": int(anomalous.sum()),
        "adaptations": sum(kept),
        "rejected": len(kept) - sum(kept),
        "TRIMMED_MAE": trimmed_mae(result.errors[rows]),
    }
    metrics |= _costs(result.costs, span)
    metrics |= _event_wise_metrics(annotations, detected[rows], span)
    scores = result.scores()[rows]
    # the rows to detect, by the suffix of SELECTIONS
    for suffix, y_true in (("", anomalous), ("_RARE", anomalous | result.rare[rows])):
        if not 0 < y_true.sum() < len(y_true):
            logger.warning("rows %s: no label variety, skipping AUC%s", rows, suffix)
            continue
        logger.info(
            "evaluating %d rows: AUC and VUS (buffer lengths 0..%d) PR/ROC%s",
            len(y_true),
            vus_buffer,
            suffix,
        )
        pr, roc = vus(y_true, scores, vus_buffer)
        metrics |= {
            f"VUS_PR{suffix}": pr,
            f"VUS_ROC{suffix}": roc,
            # step-wise AP, as VUS's eq. 12: no optimistic interpolation
            f"AUC_PR{suffix}": float(average_precision_score(y_true, scores)),
            f"AUC_ROC{suffix}": float(roc_auc_score(y_true, scores)),
        }
    return metrics


def _costs(costs: np.ndarray, span: range) -> dict[str, float]:
    """COSTS of a period: the seconds spent in it, and the memory peaks by its end;
    a batch across its start counts towards the period before.
    """
    # the first batch ending at or after the period's start, and its end
    first, last = np.searchsorted(costs[:, 0], [span.start, span.stop])
    spent = costs[last, 1:4] - (costs[first, 1:4] if span.start else 0)
    values = [*spent, *costs[last, 4:]]
    # NaN: no GPU
    return {k: float(v) for k, v in zip(COSTS, values, strict=True) if not np.isnan(v)}


def _event_wise_metrics(
    annotations: Annotations,
    detected: np.ndarray,
    span: range,
) -> dict[str, float]:
    """event_wise of each selection on the period's rows, from the intervals wholly
    inside it; selections with no event in the period are left out.
    """
    period = _within(annotations, span)
    metrics = {}
    for suffix, categories in SELECTIONS.items():
        selected = np.isin(period.category, categories)
        if not selected.any():
            logger.warning("rows %s: no %s event, skipping", span, categories)
            continue
        precision, recall, f = event_wise(period, selected, detected)
        metrics |= {
            f"EW_PRECISION{suffix}": precision,
            f"EW_RECALL{suffix}": recall,
            f"EW_F05{suffix}": f,
        }
    return metrics


def _within(annotations: Annotations, span: range) -> Annotations:
    """The intervals wholly inside the span's rows, as ESA-ADB keeps those wholly
    inside its test set, in rows from the span's start.
    """
    inside = (annotations.start >= span.start) & (annotations.end <= span.stop - 1)
    start, end, event, category = (field[inside] for field in annotations)
    return Annotations(start - span.start, end - span.start, event, category)


def task_metrics(  # noqa: PLR0913 - keyword-only
    labels: np.ndarray,
    scores: np.ndarray,
    detected: np.ndarray,
    *,
    annotations: Annotations,
    span: range,
    vus_buffer: int,
) -> dict[str, float]:
    """The MATRIX metrics of one task's rows (a span of the scored rows), NaN where
    undefined: VUS-PR without both anomalous and normal rows, F0.5 without an
    anomaly event wholly inside.
    """
    rows = slice(span.start, span.stop)
    y_true = labels[rows]
    events = _within(annotations, span)
    selected = np.isin(events.category, SELECTIONS[""])
    return {
        "VUS_PR": (
            vus(y_true, scores[rows], vus_buffer)[0]
            if 0 < y_true.sum() < len(y_true)
            else np.nan
        ),
        "EW_F05": (
            event_wise(events, selected, detected[rows])[2]
            if selected.any()
            else np.nan
        ),
    }


def transfer(matrix: np.ndarray) -> dict[str, float]:
    """The continual metrics of a results matrix R, row i the model after task i
    and column j task j, as in Faber et al.'s survey: AIP (LROC with ROC-AUC),
    BWT, FWT and FM. Each averages only its defined (not NaN) cells, a task
    without anomalies leaving its column undefined; one with none is left out.
    """
    n = len(matrix)
    if not n:
        return {}
    below = np.tril_indices(n, -1)
    values = {
        "AIP": matrix[np.tril_indices(n)],
        "BWT": matrix[below] - np.diag(matrix)[below[1]],
        "FWT": matrix[np.triu_indices(n, 1)],
        # fmax skips NaN, so only an undefined column has an undefined maximum
        "FM": np.fmax.reduce(matrix, axis=0) - matrix[-1],
    }
    return {
        name: float(v[~np.isnan(v)].mean())
        for name, v in values.items()
        if (~np.isnan(v)).any()
    }


def event_wise(
    annotations: Annotations,
    selected: np.ndarray,
    detected: np.ndarray,
    beta: float = BETA,
) -> tuple[float, float, float]:
    """Precision, recall and F-beta over events rather than rows.

    An event counts as found when an alarm overlaps it, and precision also
    drops with the share of unlabelled time that alarms cover.
    Alarm is understood as a run of consecutive rows detected as anomalyous.

    annotations: the labelled intervals, in row positions within the rows of
        `detected`.
    selected: per interval, True if its event is one to find; the rest (e.g. gaps)
        count neither as found nor as false alarms.
    detected: per row, True where the detector raises an alarm.
    beta: how much more recall weighs than precision; 0.5 favours precision.
    """
    # alarms: runs of detected rows, alarm i spanning [starts[i], stops[i])
    edges = np.diff(detected.astype(np.int8), prepend=0, append=0)
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)

    k = np.searchsorted(stops, annotations.start, side="right")
    hit = k < len(starts)
    hit[hit] = starts[k[hit]] <= annotations.end[hit]
    events = np.unique(annotations.event[selected])
    found = np.unique(annotations.event[selected & hit])

    labelled_start, labelled_end = _union(annotations.start, annotations.end)
    k = np.searchsorted(labelled_end, starts)
    true_alarm = k < len(labelled_start)
    true_alarm[true_alarm] = labelled_start[k[true_alarm]] < stops[true_alarm]
    false_alarms = int((~true_alarm).sum())

    n_alarms = len(found) + false_alarms
    precision = len(found) / n_alarms if n_alarms else 0.0
    if precision > 0:  # at 0 there is nothing to scale, and maybe no alarm at all
        # scaled by the share of unlabelled time that no alarm covers
        stops = np.minimum(stops, len(detected) - 1)  # time ends at the last row
        unlabelled = len(detected) - 1 - (labelled_end - labelled_start).sum()
        flagged = (stops - starts).sum()
        flagged_labelled = (
            _flagged_before(starts, stops, labelled_end)
            - _flagged_before(starts, stops, labelled_start)
        ).sum()
        precision *= 1 - (flagged - flagged_labelled) / unlabelled
    recall = len(found) / len(events) if len(events) else 0.0
    divider = beta**2 * precision + recall
    f = (1 + beta**2) * precision * recall / divider if divider else 0.0
    return float(precision), float(recall), float(f)


def _union(start: np.ndarray, end: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge overlapping closed intervals [start, end] into sorted disjoint ones."""
    if not len(start):
        return start, end
    order = np.argsort(start, kind="stable")
    start, reach = start[order], np.maximum.accumulate(end[order])
    new = np.r_[True, start[1:] > reach[:-1]]
    return start[new], reach[np.r_[new[1:], True]]


def _flagged_before(
    starts: np.ndarray,
    stops: np.ndarray,
    x: np.ndarray,
) -> np.ndarray:
    """For each position in `x`, how much alarm time lies before it.

    the alarms [starts, stops) are sorted and disjoint.
    """
    k = np.searchsorted(starts, x, side="right")  # alarms starting at or before x
    total = np.r_[0, np.cumsum(stops - starts)][k]  # their full lengths
    # minus the part of the last of them that runs on past x
    past = np.maximum(stops[np.maximum(k - 1, 0)] - x, 0)
    return total - np.where(k > 0, past, 0)


def trimmed_mae(errors: np.ndarray, cutoff: float = 95) -> float:
    """Compute the MAE of the errors at or below the `cutoff`th percentile."""
    return float(np.mean([c[c <= np.percentile(c, cutoff)].mean() for c in errors.T]))


def vus(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_buffer: int,
    n_thresholds: int = 250,
) -> tuple[float, float]:
    """VUS-PR and VUS-ROC (Boniol et al. 2025, arXiv:2502.13318): the range-based
    AP and ROC AUC averaged over the buffer lengths 0..max_buffer, as the authors'
    RangeAUC_volume_opt (TheDatumOrg/VUS) computes them.

    A buffer of length w gives the w // 2 rows on either side of an anomaly a
    label sqrt(1 - d / w) at distance d (overlapping buffers add up, capped at 1),
    but only on the rows a threshold detects (eq. 13): an undetected buffer is no
    false negative. Anomalies whose buffers touch merge into one event for the
    existence reward. Thresholds are `n_thresholds` scores evenly spaced in rank;
    AP is step-wise (eq. 12), ROC AUC trapezoidal from (0, 0) to (1, 1).
    """
    n = len(y_score)
    anomalous = y_true > 0
    edges = np.diff(np.r_[0, anomalous.astype(np.int8), 0])
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    positives = anomalous.sum()
    ranked = np.sort(y_score)
    thresholds = ranked[::-1][np.linspace(0, n - 1, n_thresholds).astype(np.int_)]
    detected = n - np.searchsorted(ranked, thresholds)  # rows at or above each

    # only rows within the largest buffer of an anomaly can carry a label
    half = max_buffer // 2
    region = np.unique(
        np.concatenate(
            [
                np.arange(max(s - half, 0), min(e + half, n - 1) + 1)
                for s, e in zip(starts, ends, strict=True)
            ],
        ),
    )
    by_score = np.argsort(-y_score[region], kind="stable")
    # how many region rows, and anomalies among them, each threshold detects
    hits = np.searchsorted(-y_score[region][by_score], -thresholds, side="right")
    found = np.r_[0, np.cumsum(anomalous[region][by_score])][hits]
    scores = np.r_[y_score[region], -np.inf]  # -inf: reduceat's index past the end

    prs, rocs = [], []
    for w in range(max_buffer + 1):
        h = w // 2
        d = np.arange(1, h + 1)
        rows = np.r_[(ends[:, None] + d).ravel(), (starts[:, None] - d).ravel()]
        inside = (rows >= 0) & (rows < n)
        slopes = np.tile(np.sqrt(1 - d / w), 2 * len(starts))  # d is empty for w < 2
        label = np.bincount(
            np.searchsorted(region, rows[inside]),
            slopes[inside],
            len(region),
        )
        label = np.where(anomalous[region], 1, np.minimum(label, 1))
        tp = np.r_[0, np.cumsum(label[by_score])][hits]
        # eq. 15: the mean of the anomalies and the labels, which add detected buffers
        p = positives + (tp - found) / 2

        # events: anomalies whose buffers do not touch stay apart
        apart = starts[1:] - ends[:-1] > 2 * h
        first = np.searchsorted(region, np.maximum(starts[np.r_[True, apart]] - h, 0))
        last = np.searchsorted(region, np.minimum(ends[np.r_[apart, True]] + h, n - 1))
        bounds = np.column_stack([first, last + 1]).ravel()
        peaks = np.sort(np.maximum.reduceat(scores, bounds)[::2])
        existence = (len(peaks) - np.searchsorted(peaks, thresholds)) / len(peaks)

        tpr = np.r_[0, np.minimum(tp / p, 1) * existence, 1]
        fpr = np.r_[0, (detected - tp) / (n - p), 1]
        prs.append(np.sum(np.diff(tpr[:-1]) * tp / detected))
        rocs.append(np.trapezoid(tpr, fpr))
    return float(np.mean(prs)), float(np.mean(rocs))

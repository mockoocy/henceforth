"""`henceforth plot`: <arm>/plots.html, an interactive page of an arm's outputs."""

import base64
import gzip
import html
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import altair as alt
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from henceforth.config import DataConfig
from henceforth.esa_adb import Annotations, read_annotations, row_at
from henceforth.experiment import _union, event_wise
from henceforth.thresholding import Detection

if TYPE_CHECKING:
    from collections.abc import Iterable

TEMPLATE = Path(__file__).with_name("plots.html")

STEP_MS = 30_000  # the file is a regular 30 s grid
WIDTH = 1100
BINS = 2000
MIN_MARGIN = 240
FALSE_ALARMS = 50  # shown, those furthest above the threshold

X = alt.X("time:T", title=None, scale=alt.Scale(type="utc", nice=False))
CATEGORIES = alt.Scale(
    domain=["Anomaly", "Rare Event", "Communication Gap"],
    range=["#ec4647", "#f2a600", "#6a4ce2"],
)
ZOOM = alt.selection_interval(name="zoom", bind="scales", encodings=["x"])
HOVER = alt.selection_point(
    name="hover",
    on="pointermove",
    clear="pointerout",
    nearest=True,
    fields=["time"],
    empty=False,
)


class Stream(NamedTuple):
    """One arm's outputs; rows count from the first scored one."""

    name: str
    scores: np.ndarray
    detection: Detection
    annotations: pl.DataFrame
    # intervals of rows: start, end, and what they are
    bands: list[dict]  # each category's annotations, joined over channels
    alarms: list[dict]  # runs of detected rows
    refits: list[dict]
    path: Path
    channels: tuple[str, ...]
    origin: int  # file row of the first scored row
    start_ms: int

    def ms[T: (float, np.ndarray)](self, rows: T) -> T:
        """Rows to epoch milliseconds."""
        return self.start_ms + rows * STEP_MS


def find_arms(paths: list[Path]) -> list[Path]:
    """The arms among or below `paths`; of those below, only the ones that streamed
    the whole file, not the candidates' dev runs.
    """
    arms = []
    for path in paths:
        if (path / "detection.npz").exists():
            arms.append(path)
            continue
        found = sorted(p.parent for p in path.rglob("detection.npz"))
        arms += [arm for arm in found if arm.parent.name != "dev"]
    return arms


def plot_arm(arm_dir: Path, data_root: Path | None = None) -> Path:
    """`data_root` None: the data is where the run's config.json says."""
    stream = _load(arm_dir, data_root)
    fields = {
        "NAME": html.escape(stream.name),
        "CHART": _pack(_chart(stream.channels).to_dict()),
        "OVERVIEW": _view(stream, range(len(stream.scores)), (), ""),
        "EVENTS": json.dumps(_events(stream)),
        "ALARMS": json.dumps(_false_alarms(stream)),
    }
    text = TEMPLATE.read_text()
    for key, value in fields.items():
        text = text.replace(f"@{key}@", value)
    page = arm_dir / "plots.html"
    page.write_text(text)
    return page


def _events(stream: Stream) -> list[dict]:
    """Every annotated event with as much of the stream around it, in time order."""
    events = []
    for (event, category), found in stream.annotations.group_by(
        "event",
        "category",
        maintain_order=True,
    ):
        first, last = int(found["start"].min()), int(found["end"].max())
        marked = set(found["channel"])
        channels = tuple(c for c in stream.channels if c in marked)
        scored = _score(stream, _around(stream, first, last), event)
        label = (
            f"{event} · {category} · {len(channels)} ch"
            f" · AUC-PR {scored['auc_pr']:.2f} (chance {scored['chance']:.2f})"
            f" · F0.5 {scored['f05']:.2f}"
        )
        entry = _entry(stream, first, last, channels, label)
        events.append({"event": event, "category": category} | scored | entry)
    return events


def _score(stream: Stream, rows: range, event: str) -> dict[str, float]:
    """How well the event is told from the normal rows of `rows`: those of other
    events count neither way.
    """
    start, end = pl.col("start"), pl.col("end")
    found = stream.annotations.filter(end >= rows[0], start <= rows[-1]).with_columns(
        pl.col("start", "end").clip(rows[0], rows[-1]) - rows[0],
    )
    annotations = Annotations(*(found[name].to_numpy() for name in Annotations._fields))
    y_true, others = np.zeros((2, len(rows)), np.bool_)
    for first, last, name in zip(*annotations[:3], strict=True):
        # an event between two rows is on the later one, as in the parquet
        at = int(np.ceil(first))
        (y_true if name == event else others)[at : max(at, int(last)) + 1] = True
    kept = y_true | ~others
    y_true, scores = y_true[kept], stream.scores[rows.start : rows.stop][kept]
    detected = stream.detection.detected[rows.start : rows.stop]
    _, _, f05 = event_wise(annotations, annotations.event == event, detected)
    return {
        "auc_pr": float(average_precision_score(y_true, scores)),
        "chance": float(y_true.mean()),
        "f05": float(f05),
    }


def _false_alarms(stream: Stream) -> list[dict]:
    """The detections that touch no annotation, the furthest above the threshold
    first, with the channels that were above it.
    """
    _, ratio, channel = stream.detection
    alarms = [
        (ratio[a["start"] : a["end"] + 1].max(), a["start"], a["end"])
        for a in stream.alarms
        if not any(
            b["start"] <= a["end"] + 1 and b["end"] >= a["start"] for b in stream.bands
        )
    ]
    entries = []
    for highest, start, end in sorted(alarms, reverse=True)[:FALSE_ALARMS]:
        rows = slice(start, end + 1)
        above = np.unique(channel[rows][ratio[rows] > 1])
        channels = tuple(stream.channels[c] for c in above)
        label = f"{end - start + 1} rows · error / threshold {highest:.1f}"
        entries.append(_entry(stream, start, end, channels, label))
    return entries


def _entry(
    stream: Stream,
    first: int,
    last: int,
    channels: tuple[str, ...],
    label: str,
) -> dict[str, str]:
    _, ratio, channel = stream.detection
    at = first + int(ratio[first : last + 1].argmax())
    top = stream.channels[channel[at]]
    note = f"Largest error / threshold: {ratio[at]:.2f}, {top}. "
    day = datetime.fromtimestamp(stream.ms(first) / 1000, UTC).date()
    view = _view(stream, _around(stream, first, last), channels, note)
    return {"label": f"{day} · {label}", "view": view}


def _around(stream: Stream, first: int, last: int) -> range:
    margin = max(MIN_MARGIN, (last - first) // 2)
    return range(max(0, first - margin), min(len(stream.scores), last + margin + 1))


def _view(stream: Stream, rows: range, channels: tuple[str, ...], note: str) -> str:
    """What `_chart` needs to show `rows`: its panels (without channels, the
    annotations by channel) and datasets.
    """

    def cut(intervals: Iterable[dict]) -> list[dict]:
        return [
            i
            | {
                "time": stream.ms(max(i["start"], rows[0])),
                "to": stream.ms(min(i["end"], rows[-1])),
            }
            for i in intervals
            if i["end"] >= rows[0] and i["start"] <= rows[-1]
        ]

    points, per_bin = _points(stream, rows, channels)
    drawn = "every row" if per_bin == 1 else f"min and max of every {per_bin} rows"
    return _pack(
        {
            "subtitle": f"{note}UTC. Drawn: {drawn}. "
            "Scroll to zoom, drag to pan, hover the scores.",
            "panels": [0, 1, *(3 + stream.channels.index(c) for c in channels)]
            if channels
            else [0, 1, 2],
            "points": points.to_dict(as_series=False),  # by column: far smaller
            "annotations": cut(stream.annotations.iter_rows(named=True)),
            "bands": cut(stream.bands),
            "alarms": cut(stream.alarms),
            "refits": cut(stream.refits),
        },
    )


def _pack(content: dict) -> str:
    text = json.dumps(content, allow_nan=False, separators=(",", ":"))
    return base64.b64encode(gzip.compress(text.encode(), 6)).decode()


def _load(arm_dir: Path, data_root: Path | None) -> Stream:
    run_dir = arm_dir.resolve().parents[1]
    config = json.loads((run_dir / "config.json").read_text())
    until = datetime.fromisoformat(config["training"]["until"])
    if data_root is not None:  # config.toml has the paths as written, relative
        config = tomllib.loads((run_dir / "config.toml").read_text())
    data = DataConfig.model_validate(
        config["data"],
        context={"data_root": (data_root or Path.cwd()).resolve()},
    )
    path, channels = data.path, data.columns.channels
    origin = row_at(path, until)
    timestamp = pl.col("timestamp").slice(origin, 1).dt.epoch("ms")
    start_ms = pl.scan_parquet(path).select(timestamp).collect().item()
    scores = np.load(arm_dir / "scores.npy")
    refits = json.loads((arm_dir / "refits.json").read_text())
    annotations = read_annotations(data.labels_csv, path, channels, origin)
    annotations = (
        pl.DataFrame(annotations._asdict())
        .filter(pl.col("end") >= 0, pl.col("start") < len(scores))
        # to the scored rows; past the file's ends they are infinite
        .with_columns(pl.col("start", "end").clip(0, len(scores) - 1))
        .sort("start")
    )
    unions = {
        category: _union(found["start"].to_numpy(), found["end"].to_numpy())
        for (category,), found in annotations.group_by("category")
    }
    with np.load(arm_dir / "detection.npz") as saved:
        detection = Detection(**saved)
    # where runs of detected rows start and stop, in turn
    edges = np.flatnonzero(np.diff(detection.detected, prepend=False, append=False))
    return Stream(
        name=f"{run_dir.name}/{arm_dir.resolve().relative_to(run_dir)}",
        scores=scores,
        detection=detection,
        annotations=annotations,
        bands=[
            {"start": start, "end": end, "category": category}
            for category, union in unions.items()
            for start, end in zip(*union, strict=True)
        ],
        alarms=[
            {"start": start, "end": stop - 1}
            for start, stop in edges.reshape(-1, 2).tolist()
        ],
        refits=[{"start": r["step"], "end": r["step"], **r} for r in refits],
        path=path,
        channels=channels,
        origin=origin,
        start_ms=start_ms,
    )


def _chart(channels: tuple[str, ...]) -> alt.VConcatChart:
    """The panels of every view: scores, error / threshold, annotations by channel,
    then each channel.
    The page keeps those a view needs and fills in the named datasets. Built once, as
    Altair takes seconds for 58 channels.
    """
    dash = alt.Scale(domain=[True, False], range=[[1, 0], [4, 3]])
    refits = (
        alt.Chart(alt.NamedData("refits"))
        .mark_rule(opacity=0.6)
        .encode(X, strokeDash=alt.StrokeDash("kept:N", scale=dash, title="Refit kept"))
    )
    # nearest-point cells: hovering anywhere here drives every panel's crosshair
    targets = (
        alt.Chart()
        .mark_point(opacity=0)
        .encode(X, tooltip=[_time("time"), alt.Tooltip("score:Q", format=".4~g")])
        # both here: a param on the layer chart lands on its first layer, and one
        # selection in two layers of a panel is an error in Vega
        .add_params(HOVER, ZOOM)
    )
    scores = alt.layer(
        _bands("bands"),
        refits,
        *_line("score", "symlog"),  # about linear below 1, z-scores go far above
        targets,
    ).properties(width=WIDTH, height=220)
    detections = (
        alt.layer(
            alt.Chart(alt.NamedData("alarms"))
            .mark_rect(color="gray", opacity=0.25, stroke="gray")
            .encode(X, x2="to"),
            alt.Chart(alt.InlineData([{"threshold": 1}]))
            .mark_rule(strokeDash=[4, 3])
            .encode(y="threshold:Q"),
            *_line("ratio", "symlog"),
        )
        .properties(
            width=WIDTH,
            height=110,
            title="Error / threshold, largest over channels (grey: detected)",
        )
        .add_params(ZOOM)
    )

    annotations = _bands("annotations").encode(
        tooltip=["event:N", "category:N", "channel:N", _time("time"), _time("to")],
    )
    by_channel = (
        # the stroke keeps events far shorter than a pixel visible
        annotations.mark_rect(strokeWidth=1.5, cursor="pointer")
        .encode(y=alt.Y("channel:N", sort=list(channels), title=None))
        .properties(width=WIDTH, height=alt.Step(11), title="Click to show the event")
        .add_params(ZOOM)
    )
    panels = [
        alt.layer(
            # shaded only where this channel is annotated, not wherever any is
            annotations.transform_filter(alt.datum.channel == channel),
            *_line(channel, "linear"),
        )
        .properties(width=WIDTH, height=70)
        .add_params(ZOOM)
        for channel in channels
    ]
    return (
        alt.vconcat(
            scores,
            detections,
            by_channel,
            *panels,
            data=alt.NamedData("points"),
        )
        .resolve_scale(x="shared")
        .configure_title(anchor="start")
    )


def _points(
    stream: Stream,
    rows: range,
    channels: tuple[str, ...],
) -> tuple[pl.DataFrame, int]:
    """The rows' scores, error / threshold and channel values, and how many rows went
    into each bin.
    """
    columns = [
        values[rows.start : rows.stop, None]
        for values in (stream.scores, stream.detection.ratio)
    ]
    if channels:
        values = (
            pl.scan_parquet(stream.path)
            .slice(stream.origin + rows.start, len(rows))
            .select(channels)
            .collect()
        )
        columns.append(values.to_numpy())
    per_bin = -(-len(rows) // BINS)
    at, thinned = thin(np.hstack(columns).astype(np.float64), per_bin)
    thinned[np.isinf(thinned)] = np.nan  # a threshold of 0; JSON has no infinity
    points = pl.DataFrame(thinned.round(6), schema=["score", "ratio", *channels])
    time = pl.Series("time", stream.ms(rows.start + at))
    return points.fill_nan(None).with_columns(time), per_bin


def thin(values: np.ndarray, per_bin: int) -> tuple[np.ndarray, np.ndarray]:
    if per_bin == 1:
        return np.arange(len(values), dtype=np.float64), values
    firsts = np.arange(0, len(values), per_bin)
    low = np.fmin.reduceat(values, firsts)
    high = np.fmax.reduceat(values, firsts)
    at = np.stack([firsts, firsts + per_bin / 2], axis=1).ravel()
    return at, np.stack([low, high], axis=1).reshape(-1, values.shape[1])


def _bands(dataset: str) -> alt.Chart:
    legend = alt.Legend(title="Annotated", symbolOpacity=1)
    return (
        alt.Chart(alt.NamedData(dataset))
        .mark_rect(opacity=0.25, strokeWidth=1)
        .encode(
            X,
            x2="to",
            color=alt.Color("category:N", scale=CATEGORIES, legend=legend),
            stroke=alt.Stroke("category:N", scale=CATEGORIES, legend=None),
        )
    )


def _line(column: str, scale: str) -> tuple[alt.Chart, ...]:
    """The column, and its value at the crosshair."""
    title = column.replace("channel_", "ch ")
    y = alt.Y(f"{column}:Q", title=title, scale=alt.Scale(type=scale, zero=False))
    hovered = alt.Chart().transform_filter(HOVER).encode(X)
    return (
        alt.Chart().mark_line(strokeWidth=1.25).encode(X, y),
        hovered.mark_rule(color="gray"),
        hovered.mark_text(align="left", dx=5, fontWeight="bold").encode(
            y=alt.value(8),
            text=alt.Text(f"{column}:Q", format=".4~g"),
        ),
    )


def _time(field: str) -> alt.Tooltip:
    # without a UTC time unit, Vega-Lite would format it in local time
    return alt.Tooltip(
        f"{field}:T",
        timeUnit="utcyearmonthdatehoursminutesseconds",
        format="%Y-%m-%d %H:%M:%S",
        title=field,
    )

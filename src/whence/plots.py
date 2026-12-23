"""`whence plot`: <arm>/plots.html, one interactive page of an arm's saved outputs: the
whole stream, and below it the annotated event picked, with its channels.
"""

import base64
import gzip
import html
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import altair as alt
import numpy as np
import polars as pl

from whence.config import DataConfig
from whence.esa_adb import read_annotations, row_at

TEMPLATE = Path(__file__).with_name("plots.html")

STEP_MS = 30_000  # the file is a regular 30 s grid
WIDTH = 1100
BINS = 2000
MIN_MARGIN = 240
LINE = "#257de0"
INK = "#191919"
MUTED = "#666666"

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
    """One arm's outputs; rows count from the first scored one, times are epoch ms."""

    name: str
    scores: np.ndarray
    refits: pl.DataFrame  # time, learned
    annotations: pl.DataFrame  # start, end (rows), time, to, event, category, channel
    path: Path
    channels: tuple[str, ...]
    origin: int  # file row of the first scored row
    start_ms: int


def find_arms(paths: list[Path]) -> list[Path]:
    """The arms among or below `paths`; of those below, only the ones that streamed
    the whole file, not the candidates' dev runs.
    """
    arms = []
    for path in paths:
        if (path / "scores.npy").exists():
            arms.append(path)
            continue
        found = sorted(p.parent for p in path.rglob("scores.npy"))
        arms += [arm for arm in found if arm.parent.name != "dev"]
    return arms


def plot_arm(arm_dir: Path, data_root: Path | None = None) -> Path:
    """`data_root` None: the data is where the run's config.json says."""
    stream = _load(arm_dir, data_root)
    fields = {
        "NAME": html.escape(stream.name),
        "VEGA": alt.VEGA_VERSION,
        "VEGALITE": alt.VEGALITE_VERSION,
        "VEGAEMBED": alt.VEGAEMBED_VERSION,
        "CHART": _pack(_chart(stream.channels).to_dict()),
        "OVERVIEW": _view(stream, range(len(stream.scores)), ()),
        "EVENTS": json.dumps(_events(stream)),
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
        first, last = found["start"].min(), found["end"].max()
        margin = max(MIN_MARGIN, (last - first) / 2)
        rows = range(
            max(0, int(first - margin)),
            min(len(stream.scores), int(last + margin) + 1),
        )
        marked = set(found["channel"])
        channels = tuple(c for c in stream.channels if c in marked)
        day = datetime.fromtimestamp(found["time"].min() / 1000, UTC).date()
        label = f"{day} · {event} · {category} · {len(channels)} ch"
        view = _view(stream, rows, channels)
        events.append({"event": event, "label": label, "view": view})
    return events


def _view(stream: Stream, rows: range, channels: tuple[str, ...]) -> str:
    """What `_chart` needs to show `rows`: its panels (without channels, the
    annotations by channel) and datasets.
    """
    first, last = (stream.start_ms + r * STEP_MS for r in (rows[0], rows[-1]))
    annotations = stream.annotations.filter(
        pl.col("to") >= first,
        pl.col("time") <= last,
    ).with_columns(pl.col("time", "to").clip(first, last))
    points, per_bin = _points(stream, rows, channels)
    drawn = "every row" if per_bin == 1 else f"min and max of every {per_bin} rows"
    return _pack(
        {
            "subtitle": f"UTC. Drawn: {drawn}. "
            "Scroll to zoom, drag to pan, hover the scores.",
            "panels": [0, *(2 + stream.channels.index(c) for c in channels)]
            if channels
            else [0, 1],
            "points": points.to_dict(as_series=False),  # by column: far smaller
            "intervals": annotations.drop("start", "end").to_dicts(),
            "merged": _merged(annotations).to_dicts(),
            "refits": stream.refits.filter(
                pl.col("time").is_between(first, last),
            ).to_dicts(),
        },
    )


def _pack(content: dict) -> str:
    text = json.dumps(content, allow_nan=False, separators=(",", ":"))
    return base64.b64encode(gzip.compress(text.encode(), 6)).decode()


def _load(arm_dir: Path, data_root: Path | None) -> Stream:
    run_dir = next(
        (p for p in arm_dir.resolve().parents if (p / "config.json").exists()),
        None,
    )
    if run_dir is None or not (arm_dir / "scores.npy").exists():
        msg = f"{arm_dir} is no arm of a run: expected <run>/<dev|full>/<arm>"
        raise ValueError(msg)
    config = json.loads((run_dir / "config.json").read_text())
    until = datetime.fromisoformat(config["training"]["until"])
    if data_root is not None:  # config.toml has the paths as written, relative
        config = tomllib.loads((run_dir / "config.toml").read_text())
    # runs from before the event-wise metrics do not name it
    config["data"].setdefault(
        "labels_csv",
        str(Path(config["data"]["path"]).parent / "ESA-Mission1" / "labels.csv"),
    )
    data = DataConfig.model_validate(
        config["data"],
        context={"data_root": (data_root or Path.cwd()).resolve()},
    )
    path, channels = data.path, data.columns.channels
    origin = row_at(path, until)
    timestamp = pl.col("timestamp").slice(origin, 1).dt.epoch("ms")
    start_ms = pl.scan_parquet(path).select(timestamp).collect().item()
    scores = np.load(arm_dir / "scores.npy")
    refits = [
        {
            "time": start_ms + refit["step"] * STEP_MS,
            "learned": "kept" if refit["kept"] else "rejected",
        }
        for refit in json.loads((arm_dir / "refits.json").read_text())
    ]
    annotations = read_annotations(data.labels_csv, path, channels, origin)
    return Stream(
        name=f"{run_dir.name}/{arm_dir.resolve().relative_to(run_dir)}",
        scores=scores,
        refits=pl.DataFrame(refits, schema={"time": pl.Int64, "learned": pl.String}),
        annotations=pl.DataFrame(annotations._asdict())
        .filter(pl.col("end") >= 0, pl.col("start") < len(scores))
        # to the scored rows; past the file's ends they are infinite
        .with_columns(pl.col("start", "end").clip(0, len(scores) - 1))
        .with_columns(
            time=start_ms + pl.col("start") * STEP_MS,
            to=start_ms + pl.col("end") * STEP_MS,
        )
        .sort("start"),
        path=path,
        channels=channels,
        origin=origin,
        start_ms=start_ms,
    )


def _chart(channels: tuple[str, ...]) -> alt.VConcatChart:
    """The panels of every view: scores, annotations by channel, then each channel.
    The page keeps those a view needs and fills in the named datasets. Built once, as
    Altair takes seconds for 58 channels.
    """
    learned = alt.Scale(domain=["kept", "rejected"], range=[[1, 0], [4, 3]])
    refits = (
        alt.Chart(alt.NamedData("refits"))
        .mark_rule(color=INK, opacity=0.6)
        .encode(X, strokeDash=alt.StrokeDash("learned:N", scale=learned, title="Refit"))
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
        _bands("merged"),
        refits,
        *_line("score", "symlog"),  # about linear below 1, z-scores go far above
        targets,
    ).properties(width=WIDTH, height=220)

    intervals = _bands("intervals").encode(
        tooltip=["event:N", "category:N", "channel:N", _time("time"), _time("to")],
    )
    by_channel = (
        # the stroke keeps events far shorter than a pixel visible
        intervals.mark_rect(strokeWidth=1.5, cursor="pointer")
        .encode(y=alt.Y("channel:N", sort=list(channels), title=None))
        .properties(width=WIDTH, height=alt.Step(11), title="Click to show the event")
        .add_params(ZOOM)
    )
    panels = [
        alt.layer(
            # shaded only where this channel is annotated, not wherever any is
            intervals.transform_filter(alt.datum.channel == channel),
            *_line(channel, "linear"),
        )
        .properties(width=WIDTH, height=70)
        .add_params(ZOOM)
        for channel in channels
    ]
    return (
        alt.vconcat(scores, by_channel, *panels, data=alt.NamedData("points"))
        .resolve_scale(x="shared", color="shared")
        .configure_axis(gridColor="#ececec", labelColor=MUTED, titleColor=INK)
        .configure_view(stroke=None)
        .configure_title(anchor="start")
    )


def _points(
    stream: Stream,
    rows: range,
    channels: tuple[str, ...],
) -> tuple[pl.DataFrame, int]:
    """The rows' scores and channel values, and how many rows went into each bin."""
    columns = [stream.scores[rows.start : rows.stop, None]]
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
    points = pl.DataFrame(thinned.round(6), schema=["score", *channels])
    time = pl.Series("time", stream.start_ms + (rows.start + at) * STEP_MS)
    return points.fill_nan(None).with_columns(time), per_bin


def thin(values: np.ndarray, per_bin: int) -> tuple[np.ndarray, np.ndarray]:
    if per_bin == 1:
        return np.arange(len(values), dtype=np.float64), values
    firsts = np.arange(0, len(values), per_bin)
    low = np.fmin.reduceat(values, firsts)
    high = np.fmax.reduceat(values, firsts)
    at = np.stack([firsts, firsts + per_bin / 2], axis=1).ravel()
    return at, np.stack([low, high], axis=1).reshape(-1, values.shape[1])


def _merged(intervals: pl.DataFrame) -> pl.DataFrame:
    after_gap = pl.col("time") > pl.col("to").cum_max().shift(1)
    return (
        intervals.sort("time")
        .with_columns(run=after_gap.fill_null(value=False).cum_sum().over("category"))
        .group_by("category", "run", maintain_order=True)
        .agg(pl.min("time"), pl.max("to"))
    )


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
        alt.Chart().mark_line(color=LINE, strokeWidth=1.25).encode(X, y),
        hovered.mark_rule(color=MUTED, strokeWidth=0.75),
        hovered.mark_text(align="left", dx=5, color=INK, fontWeight="bold").encode(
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

"""MMPAD (Yeh 2026, arXiv 2604.02445), the multidimensional matrix profile for anomaly
detection, after its source: https://github.com/mcyeh/mmpad_tsb (Apache-2.0).
"""

import math
from typing import TYPE_CHECKING, Literal

import torch

if TYPE_CHECKING:
    from pathlib import Path

EPS = 1e-6  # the least standard deviation of a window, as theirs
# of MmpadConfig's chunk, block and sample
DEFAULT_CHUNK = 512
DEFAULT_BLOCK = 2**25
DEFAULT_SAMPLE = 16


class Mmpad:
    """Scores a window by its distance to its `n_neighbors`-th nearest neighbour,
    two windows being as far apart as their `dim`-th most distant channel.

    Theirs compares a window with the whole series. Here the series is a stream, so
    it is the windows that start up to `history` rows before it (a left matrix
    profile), outside the same exclusion zone of half a window.

    Their moving average over the windows covering a row is the harness's "mean"
    aggregation, every row of a window getting the window's score. Their scaling of
    the scores to [0, 1] needs the whole series, so it is left out.

    Everything stays on `device`: a batch's windows come in, its scores go out.
    """

    def __init__(  # noqa: PLR0913 - keyword-only, mirrors MmpadConfig
        self,
        *,
        n_targets: int,
        window_size: int,
        history: int,
        dim: int,
        flat_mode: Literal["eps", "invalid"] = "eps",
        n_neighbors: int,
        device: str,
        chunk: int = DEFAULT_CHUNK,
        block: int = DEFAULT_BLOCK,
        sample: int = DEFAULT_SAMPLE,
    ) -> None:
        self._chunk = chunk
        self._block = block
        self._sample = sample
        self._n_targets = n_targets
        self._window_size = window_size
        self._history = history
        self._dim = dim
        # What a constant window's values become. Zeros correlate 0 with everything;
        # NaN stays NaN, which ranks last and which no bound counts.
        self._flat = 0.0 if flat_mode == "eps" else torch.nan
        self._n_neighbors = n_neighbors
        self._exclude = window_size // 2
        self._device = device
        # (rows, n_targets): the last `history` before the next window's first row
        self._past: torch.Tensor | None = None
        # The normalized windows that start in them, made from them when first needed.
        # A ring written in place: (n_targets, windows, m), the row each starts at,
        # and the next one's.
        self._ring: torch.Tensor | None = None
        self._starts: torch.Tensor | None = None
        self._next = 0

    def _rows(self, windows: torch.Tensor) -> torch.Tensor:
        """The rows that consecutive windows span."""
        targets = windows[:, :, : self._n_targets]
        return torch.cat([targets[:, 0], targets[-1, 1:]]).to(self._device)

    def fit(self, windows: torch.Tensor) -> None:
        self._past, self._ring = self._rows(windows)[-self._history :], None

    @torch.no_grad()
    def predict(self, windows: torch.Tensor) -> torch.Tensor:
        """(B, m, n_features) -> (B, m, n_targets): one score per window, repeated
        over its rows and the channels.
        """
        assert self._past is not None
        rows = torch.cat([self._past, self._rows(windows)])
        every = rows.T.unfold(1, self._window_size, 1)  # (n_targets, windows, m)
        past, new = every.split([len(self._past), len(windows)], dim=1)
        if self._ring is None:
            # room for a chunk more, so that adding one drops nothing it needs
            size = self._history + self._chunk
            self._ring = past.new_empty(self._n_targets, size, self._window_size)
            self._starts = torch.empty(size, dtype=torch.int64, device=self._device)
            self._next = 0
            for chunk in past.split(self._chunk, dim=1):
                self._add(chunk)
        chunks = new.split(self._chunk, dim=1)
        scores = [self._distances(*self._add(c)) for c in chunks]
        self._past = rows[: every.shape[1]][-self._history :]
        shape = (-1, self._window_size, self._n_targets)
        # moved before it is expanded: one number per window
        return torch.cat(scores).cpu()[:, None, None].expand(shape)

    def _add(self, windows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Puts the next windows, (n_targets, at most a chunk, m), in the ring, over the
        oldest. Returns them normalized, and the rows they start at.

        Each is centred and scaled so that dot products are correlations, but for the
        constant ones (see `_flat`).
        """
        assert self._ring is not None
        assert self._starts is not None
        flat = windows.amax(-1, keepdim=True) == windows.amin(-1, keepdim=True)
        unit = windows - windows.mean(-1, keepdim=True)
        unit.masked_fill_(flat, self._flat)
        std = unit.square().mean(-1, keepdim=True).sqrt().clamp_min(EPS)
        unit = (unit / (std * math.sqrt(self._window_size))).contiguous()

        starts = self._next + torch.arange(unit.shape[1], device=self._device)
        slots = starts % len(self._starts)
        self._ring[:, slots], self._starts[slots] = unit, starts
        self._next += len(starts)
        return unit, starts

    def _distances(self, unit: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
        """1 - the correlation with the n_neighbors-th neighbour, per window: the
        squared z-normalized distance over 2m.
        """
        assert self._ring is not None
        assert self._starts is not None
        # the part filled so far: a long history takes most of the stream to fill
        ring, past = self._ring[:, : self._next], self._starts[: self._next]
        # Ranking the channels is the slow part, so only the pairs that can matter are
        # ranked. The k-th neighbour among every `sample`-th window is seldom nearer
        # than the k-th of all, so it bounds it ...
        every = slice(None, None, self._sample)
        bound, found = self._kth(
            self._similarity(unit, starts, ring[:, every], past[every]),
            past[every],
        )
        bound.masked_fill_(~found, -torch.inf)
        similarity = self._similarity(unit, starts, ring, past, bound)
        kth, found = self._kth(similarity, past)
        # ... and where k are found within the bound, no pair left out is among them.
        redo = ~found & bound.isfinite()
        if redo.any():
            similarity = self._similarity(unit[:, redo], starts[redo], ring, past)
            kth[redo] = self._kth(similarity, past)[0]
        # no neighbour at all, for want of channels that are not constant: 0, as theirs
        kth.masked_fill_(kth == -torch.inf, 1)
        return (1 - kth).clamp_min(0)  # rounding may exceed a correlation of 1

    def _similarity(
        self,
        unit: torch.Tensor,
        starts: torch.Tensor,
        ring: torch.Tensor,
        past: torch.Tensor,
        bound: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """(windows, neighbours): each pair's `dim`-th lowest correlation over the
        channels; -inf outside the history, and, given a `bound` per window, below it.
        """
        n_channels, n_windows = unit.shape[:2]
        similarity = unit.new_full((n_windows, len(past)), -torch.inf)
        start = starts[:, None]
        # Split by neighbour, not by window: a product with few rows is many times
        # slower per correlation.
        size = max(1, self._block // (n_channels * n_windows))
        for first in range(0, len(past), size):
            part = slice(first, first + size)
            correlations = unit @ ring[:, part].mT
            near = past[part] < start - self._exclude
            near &= past[part] >= start - self._history
            if bound is None:
                ranked = self._rank(correlations)
                similarity[:, part] = ranked.masked_fill_(~near, -torch.inf)
                continue
            # the dim-th lowest reaches the bound if fewer than dim are below it
            below = (correlations < bound[:, None]).sum(0, dtype=torch.int16)
            near &= below < self._dim
            window, other = near.nonzero(as_tuple=True)
            if len(window):
                ranked = self._rank(correlations[:, window, other])
                similarity[window, first + other] = ranked
        return similarity

    def _kth(
        self,
        similarity: torch.Tensor,
        past: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per window, its similarity to its n_neighbors-th neighbour, or to the last
        there is, and whether there were as many.
        """
        # each neighbour rules out at most 2 * exclude windows, itself included
        n = min(2 * self._exclude * self._n_neighbors, len(past))
        left, index = similarity.topk(n)
        at = past[index]
        kth = left[:, :1]
        for _ in range(self._n_neighbors):
            nearest, i = left.max(dim=1, keepdim=True)
            found = nearest.isfinite()
            kth = torch.where(found, nearest, kth)
            apart = at - at.gather(1, i)
            near = (apart >= -self._exclude) & (apart < self._exclude)
            left.masked_fill_(near, -torch.inf)
        return kth[:, 0], found[:, 0]

    def _rank(self, correlations: torch.Tensor) -> torch.Tensor:
        """The `dim`-th lowest over the channels, per pair: they are ranked before the
        neighbours are chosen. -inf, no neighbour, if fewer have a correlation (NaN
        ranks highest). Overwrites its input.
        """
        higher = len(correlations) - self._dim
        if higher > 3:  # noqa: PLR2004 - where kthvalue overtakes dropping the highest
            ranked = correlations.kthvalue(self._dim, dim=0).values
        else:
            for _ in range(higher):
                highest = correlations.argmax(0, keepdim=True)
                correlations.scatter_(0, highest, -torch.inf)
            ranked = correlations.amax(0)
        return ranked.nan_to_num_(nan=-torch.inf)

    def save(self, path: Path) -> None:
        torch.save(self._past, path)  # the ring follows from it

    def load(self, path: Path) -> None:
        self._past, self._ring = torch.load(path, map_location=self._device), None

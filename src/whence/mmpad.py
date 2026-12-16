"""MMPAD (Yeh 2026, arXiv 2604.02445), the multidimensional matrix profile for anomaly
detection, after its source: https://github.com/mcyeh/mmpad_tsb (Apache-2.0).
"""

import math
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from pathlib import Path

EPS = 1e-6  # the least standard deviation of a window, as theirs
CHUNK = 512  # windows scored at once
BLOCK = 2**25  # channel x window x neighbour correlations in memory at once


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
        n_neighbors: int,
        device: str,
    ) -> None:
        self._n_targets = n_targets
        self._window_size = window_size
        self._history = history
        self._dim = dim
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
            size = self._history + CHUNK
            self._ring = past.new_zeros(self._n_targets, size, self._window_size)
            # before any window's history, so never a neighbour
            self._starts = torch.full((size,), -size, device=self._device)
            self._next = 0
            for chunk in past.split(CHUNK, dim=1):
                self._add(chunk)
        scores = [self._distances(*self._add(c)) for c in new.split(CHUNK, dim=1)]
        self._past = rows[: every.shape[1]][-self._history :]
        shape = (-1, self._window_size, self._n_targets)
        # moved before it is expanded: one number per window
        return torch.cat(scores).cpu()[:, None, None].expand(shape)

    def _add(self, windows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Puts the next windows, (n_targets, at most CHUNK, m), in the ring, over the
        oldest. Returns them normalized, and the rows they start at.

        Each is centred and scaled so that dot products are correlations. A constant
        one becomes zeros: it correlates 0 with every other, constant ones included
        (their flat_mode "eps").
        """
        assert self._ring is not None
        assert self._starts is not None
        constant = windows.amax(-1, keepdim=True) == windows.amin(-1, keepdim=True)
        unit = (windows - windows.mean(-1, keepdim=True)).masked_fill_(constant, 0)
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
        # Split by neighbour, not by window: a product with few rows is many times
        # slower per correlation.
        size = max(1, BLOCK // unit.shape[:2].numel())
        similarity = torch.cat(
            [self._rank(unit @ ring.mT) for ring in self._ring.split(size, dim=1)],
            dim=1,
        )
        start = starts[:, None]
        similarity.masked_fill_(self._starts >= start - self._exclude, -torch.inf)
        similarity.masked_fill_(self._starts < start - self._history, -torch.inf)
        # each neighbour rules out at most 2 * exclude windows, itself included
        n = min(2 * self._exclude * self._n_neighbors, similarity.shape[1])
        left, index = similarity.topk(n)
        at = self._starts[index]
        kth = left[:, :1]
        for _ in range(self._n_neighbors):
            nearest, i = left.max(dim=1, keepdim=True)
            # with fewer than n_neighbors of them, the last one found
            kth = torch.where(nearest.isfinite(), nearest, kth)
            apart = at - at.gather(1, i)
            near = (apart >= -self._exclude) & (apart < self._exclude)
            left.masked_fill_(near, -torch.inf)
        return (1 - kth[:, 0]).clamp_min(0)  # rounding may exceed a correlation of 1

    def _rank(self, correlations: torch.Tensor) -> torch.Tensor:
        """The `dim`-th lowest over the channels, per pair: they are ranked before the
        neighbours are chosen. Overwrites its input.
        """
        higher = len(correlations) - self._dim
        if higher > 3:  # noqa: PLR2004 - where kthvalue overtakes dropping the highest
            return correlations.kthvalue(self._dim, dim=0).values
        for _ in range(higher):
            highest = correlations.argmax(0, keepdim=True)
            correlations.scatter_(0, highest, -torch.inf)
        return correlations.amax(0)

    def save(self, path: Path) -> None:
        torch.save(self._past, path)  # the ring follows from it

    def load(self, path: Path) -> None:
        self._past, self._ring = torch.load(path, map_location=self._device), None

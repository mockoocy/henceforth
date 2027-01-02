"""A joint left matrix profile in a fixed PCA basis of the target channels."""

import math
from typing import TYPE_CHECKING

import torch

from henceforth.matrix_profile import DEFAULT_CHUNK, LeftProfile

if TYPE_CHECKING:
    from pathlib import Path


class PcaMp(LeftProfile):
    """Match complete trajectories in the leading principal components.

    Standardize on the initial rows, then optionally give each retained component
    unit variance. Keeping those scales across windows preserves changes in level.
    The distance is RMS over time and components, with one neighbour start shared
    by all components. Only the history rolls forward.
    """

    def __init__(  # noqa: PLR0913 - keyword-only, mirrors PcaMpConfig
        self,
        *,
        n_targets: int,
        window_size: int,
        history: int,
        n_components: int,
        whiten: bool = True,
        n_neighbors: int,
        device: str,
        chunk: int = DEFAULT_CHUNK,
    ) -> None:
        super().__init__(
            n_targets=n_targets,
            window_size=window_size,
            history=history,
            n_neighbors=n_neighbors,
            device=device,
            chunk=chunk,
        )
        if not 1 <= n_components <= n_targets:
            msg = f"n_components must be between 1 and {n_targets} target channels"
            raise ValueError(msg)
        self._n_components = n_components
        self._whiten = whiten

    @torch.no_grad()
    def fit(self, windows: torch.Tensor) -> None:
        # Count each row once, including those older than the rolling history.
        rows = self._rows(windows).double()
        self._scale, self._mean = torch.std_mean(rows, dim=0, correction=0)
        standardized = self._standardize(rows)
        covariance = standardized.T @ standardized / (len(rows) - 1)
        values, vectors = torch.linalg.eigh(covariance)
        self._variance = values.flip(0).clamp_min(0)
        tolerance = self._variance[0] * len(values) * torch.finfo(values.dtype).eps
        # Without whitening the full orthogonal basis implements standardized L2,
        # even when some targets are linearly dependent during training.
        if self._variance[0] == 0 or (
            self._whiten and self._variance[self._n_components - 1] <= tolerance
        ):
            rank = int((self._variance > tolerance).sum())
            msg = f"n_components={self._n_components} exceeds training rank {rank}"
            raise ValueError(msg)
        self._components = vectors[:, -self._n_components :].flip(1)
        self._past = self._project(rows[-self._history :])

    def _standardize(self, rows: torch.Tensor) -> torch.Tensor:
        # A constant training channel has no scale. Give it zero weight throughout.
        inverse = self._scale.reciprocal().masked_fill_(self._scale == 0, 0)
        return (rows - self._mean) * inverse

    def _project(self, rows: torch.Tensor) -> torch.Tensor:
        pc = self._standardize(rows) @ self._components
        if self._whiten:
            pc /= self._variance[: self._n_components].sqrt()
        return pc

    def diagnostics(self, channels: tuple[str, ...]) -> dict[str, object]:
        """Rows of components are unit axes in standardized channel order."""
        total = self._variance.sum()
        retained = self._variance[: self._n_components]
        components = self._components.T.tolist()
        return {
            "channels": channels,
            "mean": self._mean.tolist(),
            "scale": self._scale.tolist(),
            "components": components,
            "component_scores": {
                component_id: dict(
                    sorted(
                        zip(channels, component, strict=False),
                        key=lambda tup: abs(tup[1]),
                        reverse=True,
                    )
                )
                for component_id, component in enumerate(components)
            },
            "explained_variance": retained.tolist(),
            "explained_variance_ratio": (retained / total).tolist(),
            "retained_variance_ratio": (retained.sum() / total).item(),
            "whiten": self._whiten,
        }

    @torch.no_grad()
    def predict(self, windows: torch.Tensor) -> torch.Tensor:
        rows = torch.cat([self._past, self._project(self._rows(windows))])
        # Each row of 'every' is a flattened (time, component) window. Overlapping
        # windows share storage, even for long histories.
        every = rows.unfold(0, self._window_size, 1).transpose(1, 2).flatten(1)
        scores = [
            self._distances(every, first, min(first + self._chunk, len(every)))
            for first in range(len(self._past), len(every), self._chunk)
        ]
        # The last m - 1 rows will come in again with the next batch.
        self._past = rows[: len(every)][-self._history :].clone()
        shape = (-1, self._window_size, self._n_targets)
        score = torch.cat(scores).to(device="cpu", dtype=windows.dtype)
        return score[:, None, None].expand(shape)

    def _distances(self, every: torch.Tensor, first: int, stop: int) -> torch.Tensor:
        """One joint search for each query in [first, stop)."""
        left = max(0, first - self._history)
        right = stop - 1 - self._exclude
        past = torch.arange(left, right, device=self._device)
        start = torch.arange(first, stop, device=self._device)[:, None]
        # Negate for the shared largest-similarity search. The mask applies the
        # history and exclusion zone separately to each query in the chunk.
        similarity = torch.cdist(every[first:stop], every[left:right]).neg_()
        similarity.masked_fill_(past < start - self._history, -torch.inf)
        similarity.masked_fill_(past >= start - self._exclude, -torch.inf)
        kth, _ = self._kth(similarity, past)
        return -kth / math.sqrt(every.shape[1])

    def save(self, path: Path) -> None:
        torch.save(
            (self._mean, self._scale, self._components, self._variance, self._past),
            path,
        )

    def load(self, path: Path) -> None:
        self._mean, self._scale, self._components, self._variance, self._past = (
            torch.load(path, map_location=self._device, weights_only=True)
        )

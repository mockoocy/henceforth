"""Shared left-profile search following MMPAD's neighbour exclusion rule.

See https://github.com/mcyeh/mmpad_tsb (Apache-2.0).
"""

import torch

DEFAULT_CHUNK = 512


class LeftProfile:
    def __init__(  # noqa: PLR0913 - common search parameters
        self,
        *,
        n_targets: int,
        window_size: int,
        history: int,
        n_neighbors: int,
        device: str,
        chunk: int,
    ) -> None:
        self._n_targets = n_targets
        self._window_size = window_size
        self._history = history
        self._n_neighbors = n_neighbors
        self._exclude = window_size // 2
        self._device = device
        self._chunk = chunk

    def _rows(self, windows: torch.Tensor) -> torch.Tensor:
        """The rows that consecutive windows span."""
        targets = windows[:, :, : self._n_targets]
        return torch.cat([targets[:, 0], targets[-1, 1:]]).to(self._device)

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

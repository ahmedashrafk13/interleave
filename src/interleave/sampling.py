from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Draw:
    """How to pick one token from one row of logits."""

    temperature: float
    top_p: float
    uniform: float
    mask: np.ndarray | None = None


def uniform_for(seed: int, output_index: int, position: int) -> float:
    """The random number for one output position.

    It depends only on the request's seed and the position, never on a shared generator, so a
    seeded request gives the same draws whatever else is in the batch, and after a preemption.
    """
    return random.Random(f"{seed}/{output_index}/{position}").random()


def sample(logits: Tensor, draws: list[Draw]) -> list[int]:
    """Pick one token id per row. `logits` is (rows, vocab) in fp32 and may be overwritten."""
    masked = [i for i, d in enumerate(draws) if d.mask is not None]
    if masked:
        allowed = np.stack([d.mask for d in draws if d.mask is not None])
        rows = torch.tensor(masked, device=logits.device)
        blocked = ~torch.from_numpy(allowed).to(logits.device)
        logits[rows] = logits[rows].masked_fill(blocked, float("-inf"))

    picks = logits.argmax(-1)
    warm = [i for i, d in enumerate(draws) if d.temperature > 0]
    if warm:
        rows = torch.tensor(warm, device=logits.device)
        params = torch.tensor(
            [[draws[i].temperature, draws[i].top_p, draws[i].uniform] for i in warm],
            device=logits.device,
        )
        temperature, top_p, uniform = torch.split(params, 1, dim=1)
        probs = torch.softmax(logits[rows] / temperature, dim=-1)
        probs, order = probs.sort(dim=-1, descending=True)
        cumulative = probs.cumsum(-1)
        # Keep the smallest prefix whose mass reaches top_p: a token stays if the mass before it
        # is still below the threshold. The most likely token therefore always stays.
        kept = (cumulative - probs) < top_p
        mass = (probs * kept).sum(-1, keepdim=True)
        index = (cumulative <= uniform * mass).sum(-1, keepdim=True)
        # Rounding can push the index past the kept prefix, so clamp it to the last kept token.
        index = torch.minimum(index, kept.sum(-1, keepdim=True) - 1)
        picks[rows] = order.gather(1, index).squeeze(1)
    return [int(t) for t in picks.tolist()]

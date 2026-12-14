"""
Paired byte histories with equal scalar decay and different correct write locations.
"""

from dataclasses import dataclass
from random import Random

import torch
from torch import Tensor

KEYS = b"ABCDEFGH"
VALUES = b"01234567"
RECORDS = 8
EXTRA_RECORDS = 12


@dataclass(frozen=True)
class PairsType:
    tokens: Tensor
    old: Tensor
    new: Tensor

    @property
    def answers(self) -> Tensor:
        positions = torch.stack((self.old, self.new), dim=1).flatten()
        return self.tokens.gather(1, positions[:, None]).squeeze(1)

    def late_decoy(self) -> Tensor:
        """
        Mention the queried key again in the penultimate distractor, outside the final convolution.
        """
        if self.tokens.size(1) < 3 * (RECORDS + 2) + 2:
            raise ValueError("The late decoy requires extended histories.")
        changed = self.tokens.clone()
        changed[:, -8] = self.tokens[:, -1]
        return changed


def histories(rng: Random, count: int, *, held_out: bool) -> PairsType:
    """
    Each record is (decoy, owner, value). Only the owner receives the assignment.
    The queried key appears exactly twice before the question. Its second
    appearance has a reserved counterpart in test pairs, in either order.
    """
    rows = []
    old = []
    new = []
    for _ in range(count):
        key = rng.choice(KEYS)
        others = [k for k in KEYS if k != key]
        partner = KEYS[KEYS.index(key) ^ 1]
        rival = partner if held_out else rng.choice([k for k in others if k != partner])
        # Always leave one whole record between the edit and the final query.
        first, second = sorted(rng.sample(range(RECORDS - 1), 2))
        before, after = rng.sample(VALUES, 2)
        keep = []
        for i in range(RECORDS):
            if i == first:
                keep.extend((rng.choice(others), key, before))
            elif i == second:
                keep.extend((key, rival, after))
            else:
                keep.extend((*rng.sample(others, 2), rng.choice(VALUES)))
        keep.extend((ord("?"), key))
        revise = keep.copy()
        index = 3 * second
        revise[index], revise[index + 1] = keep[index + 1], keep[index]
        rows.extend((keep, revise))
        old.append(3 * first + 2)
        new.append(index + 2)

    return PairsType(torch.tensor(rows), torch.tensor(old), torch.tensor(new))


def extend(rng: Random, pairs: PairsType) -> PairsType:
    """
    Insert the same conflicting distractor stream in both branches before the question.
    """
    tails = []
    for key in pairs.tokens[::2, -1].tolist():
        others = [k for k in KEYS if k != key]
        tail = []
        for _ in range(EXTRA_RECORDS):
            tail.extend((*rng.sample(others, 2), rng.choice(VALUES)))
        tails.extend((tail, tail))
    tokens = torch.cat((pairs.tokens[:, :-2], torch.tensor(tails), pairs.tokens[:, -2:]), dim=1)
    return PairsType(tokens, pairs.old, pairs.new)

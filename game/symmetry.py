"""Physical D4 geometry; scores remain relative to the player to move."""
from . import EDGES

INDEX = {p: i for i, p in enumerate(EDGES)}
MAPS = []
for transform in range(8):
    mapping = []
    for x, y in EDGES:
        if transform >= 4:
            x = 10-x
        for _ in range(transform % 4):
            x, y = 10-y, x
        mapping.append(INDEX[x, y])
    MAPS.append(tuple(mapping))
MAPS = tuple(MAPS)


def canonical_state(state):
    masks = [sum(1 << m[e] for e in range(60) if state.mask >> e & 1) for m in MAPS]
    best = min(masks)
    return (best, state.own, state.other), tuple(i for i, mask in enumerate(masks) if mask == best)

"""Independent coordinate-based rules and exhaustive future-margin reference."""
from functools import lru_cache


def geometry(w=5, h=5):
    edges = [(2*c+1, 2*r) for r in range(h+1) for c in range(w)]
    edges += [(2*c, 2*r+1) for r in range(h) for c in range(w+1)]
    index = {point: i for i, point in enumerate(edges)}
    boxes = []
    for r in range(h):
        for c in range(w):
            sides = [(2*c+1, 2*r), (2*c+2, 2*r+1), (2*c+1, 2*r+2), (2*c, 2*r+1)]
            boxes.append(sum(1 << index[point] for point in sides))
    return edges, boxes


def gain(mask, e, boxes):
    edge = 1 << e
    if mask & edge:
        return 0
    return sum((box & ~mask) == edge for box in boxes)


def solver(w=5, h=5):
    """Return independent value and optimal-action functions for small positions."""
    edges, boxes = geometry(w, h)
    full = (1 << len(edges)) - 1

    def actions(mask):
        for e in range(len(edges)):
            if mask >> e & 1:
                continue
            q = gain(mask, e, boxes)
            child = value(mask | (1 << e))
            # A capture keeps the mover's perspective.
            yield e, q + child if q else -child

    @lru_cache(None)
    def value(mask):
        return 0 if mask == full else max(v for _, v in actions(mask))

    def optimal(mask):
        best = value(mask)
        return [e for e, v in actions(mask) if v == best]

    return value, optimal

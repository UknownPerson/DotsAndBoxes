"""Model-owned graph descriptors. No search, games, or outcome labels here."""
import numpy as np
from game import BOXES, EDGES

SCHEMA = 'early_structure_v1'
ADJ = tuple(tuple(i for i, box in enumerate(BOXES) if box >> e & 1) for e in range(60))


def describe(mask, own, other):
    degree = [(box & ~mask).bit_count() for box in BOXES]
    neighbours = [[] for _ in BOXES]
    ports = [0] * 25
    gains, thirds = [0] * 60, [0] * 60
    for e, ab in enumerate(ADJ):
        if mask >> e & 1:
            continue
        gains[e] = sum(degree[b] == 1 for b in ab)
        thirds[e] = sum(degree[b] == 2 for b in ab)
        if len(ab) == 1:
            ports[ab[0]] += 1
        else:
            a, b = ab
            neighbours[a].append(b)
            neighbours[b].append(a)
    legal = [e for e in range(60) if not mask >> e & 1]
    out = np.zeros(32, np.float32)
    out[:10] = [own, other, len(legal), sum(d > 0 for d in degree),
        sum(gains[e] == thirds[e] == 0 for e in legal), sum(gains[e] > 0 for e in legal),
        *[degree.count(d) for d in range(1, 5)]]
    # Components of degree-two boxes only: unresolved ends may lead to junctions.
    seen, sizes = set(), [0] * 25
    for start in range(25):
        if degree[start] != 2 or start in seen:
            continue
        group = [start]
        seen.add(start)
        for a in group:
            for b in neighbours[a]:
                if degree[b] == 2 and b not in seen:
                    seen.add(b)
                    group.append(b)
        n = len(group)
        links = sum(sum(degree[b] == 2 for b in neighbours[a]) for a in group) // 2
        loop = links == n
        for a in group:
            sizes[a] = n
        if loop:
            out[14] += 1
            out[15] += n
        elif n >= 3:
            out[10] += 1
            out[13] += n
        else:
            out[11 if n == 2 else 12] += 1
        out[24] = max(out[24], n)
    seen = set()
    for start in range(25):
        if not degree[start] or start in seen:
            continue
        group = [start]
        seen.add(start)
        for a in group:
            for b in neighbours[a]:
                if b not in seen:
                    seen.add(b)
                    group.append(b)
        out[16] += 1
        if all(degree[a] == 2 for a in group):
            boundary = sum(ports[a] for a in group)
            if boundary == 2:
                out[17] += 1
                out[20 if len(group) < 3 else 25] += len(group)
            elif boundary == 0:
                out[18] += 1
    out[19] = sum(ports)
    out[21] = (int(out[2] - out[3])) % 2
    out[22] = mask.bit_count() / 60
    out[23] = max(gains)
    # All degree-one boxes are immediately available, not necessarily best to take.
    out[26] = out[6]
    out[31] = 1
    return out, degree, neighbours, gains, thirds, sizes


def chains(degree, neighbours):
    size, loop = [0]*25, [0]*25
    seen = [False]*25
    for start in range(25):
        if degree[start] != 2 or seen[start]:
            continue
        group = [start]
        seen[start] = True
        for box in group:
            for other in neighbours[box]:
                if degree[other] == 2 and not seen[other]:
                    seen[other] = True
                    group.append(other)
        closed = all(sum(degree[other] == 2 for other in neighbours[box]) == 2 for box in group)
        for box in group:
            size[box], loop[box] = len(group), int(closed)
    return size, loop

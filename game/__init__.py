"""Rules use scores relative to the player about to move."""
from dataclasses import dataclass
from .reference import geometry, gain

EDGES, BOXES = geometry()
FULL = (1 << 60) - 1


@dataclass(frozen=True)
class State:
    mask: int = 0
    own: int = 0
    other: int = 0

    def __post_init__(self):
        if not 0 <= self.mask <= FULL or min(self.own, self.other) < 0:
            raise ValueError('Invalid board or score')
        completed = sum(self.mask & b == b for b in BOXES)
        if self.own + self.other != completed:
            raise ValueError('Scores must equal the number of completed boxes')

    @property
    def terminal(self):
        return self.own >= 13 or self.other >= 13 or self.mask == FULL

    def legal_actions(self):
        return [] if self.terminal else [e for e in range(60) if not self.mask >> e & 1]

    def play(self, action):
        if self.terminal or not 0 <= action < 60 or self.mask >> action & 1:
            raise ValueError('Illegal action')
        captured = gain(self.mask, action, BOXES)
        scores = (self.own + captured, self.other) if captured else (self.other, self.own)
        return State(self.mask | 1 << action, *scores), captured > 0

    def payload(self):
        return dict(mask=str(self.mask), own=self.own, other=self.other)

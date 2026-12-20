"""Generate small exact endgame datasets for a pipeline smoke test."""
import argparse
import json
from pathlib import Path
import random
import subprocess

from game import BOXES, FULL, State
from game.play import DEFAULT
from game.symmetry import canonical_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=DEFAULT)
    parser.add_argument('--out', type=Path, default=Path('build/demo'))
    args = parser.parse_args()
    rng = random.Random(42)
    seen = set()
    args.out.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen([args.engine.resolve(), '--solve', '--proof-extension', 'mixed'],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as bot:
        for name, count in [('train', 64), ('validation', 16)]:
            rows = []
            for _ in range(2000):
                mask = FULL ^ sum(1 << e for e in rng.sample(range(60), rng.randint(7, 11)))
                boxes = sum(mask & b == b for b in BOXES)
                own = rng.randint(max(0, boxes-12), min(12, boxes))
                s = State(mask, own, boxes-own)
                key, _ = canonical_state(s)
                if key in seen:
                    continue
                print(json.dumps(s.payload()), file=bot.stdin, flush=True)
                out = json.loads(bot.stdout.readline())
                if not out['exact'] or bool(out['winning']) != bool(len(rows) % 2):
                    continue
                seen.add(key)
                row = dict(s.payload(), value=int(bool(out['winning'])), winning=out['winning'])
                rows.append(json.dumps(row))
                if len(rows) == count:
                    break
            if len(rows) < count:
                raise RuntimeError('Too few solved examples')
            (args.out / (name+'.jsonl')).write_text('\n'.join(rows)+'\n', encoding='utf-8')
            print(name, len(rows))


if __name__ == '__main__':
    main()

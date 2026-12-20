"""Play locally against the engine, or run a short self-play match."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from . import State

DEFAULT = Path(__file__).resolve().parents[1] / 'build' / ('dots.exe' if os.name == 'nt' else 'dots')


def board(mask):
    def label(e, filled):
        return filled if mask >> e & 1 else f'{e:02d}'

    for r in range(6):
        print('+' + '+'.join(label(r*5+c, '--') for c in range(5)) + '+')
        if r < 5:
            print(' '.join(label(30+r*6+c, '| ') for c in range(6)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', type=Path, default=DEFAULT)
    parser.add_argument('--ms', type=int, default=100)
    parser.add_argument('--self-play', action='store_true')
    parser.add_argument('--second', action='store_true', help='Let the engine move first')
    args = parser.parse_args()
    if args.ms < 1:
        parser.error('--ms must be positive')
    state, player = State(), 0
    with subprocess.Popen([args.engine.resolve(), '--analyze'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as bot:
        while not state.terminal:
            if not args.self_play and player == int(args.second):
                board(state.mask)
                print(f'You {state.own}  Engine {state.other}')
                answer = input('Edge number or q to quit: ').strip()
                if answer.lower() == 'q':
                    return
                if not answer.isdecimal() or int(answer) not in state.legal_actions():
                    print('Select a free edge.')
                    continue
                action = int(answer)
            else:
                print(json.dumps(dict(state.payload(), ms=args.ms)), file=bot.stdin, flush=True)
                response = bot.stdout.readline()
                if not response:
                    raise SystemExit('Engine stopped without returning a move.')
                action = json.loads(response)['move']
                print(f'Player {player} chose {action}')
            state, again = state.play(action)
            if not again:
                player = 1-player
        board(state.mask)
        print(f'Player {player} wins {state.own}-{state.other}')


if __name__ == '__main__':
    main()

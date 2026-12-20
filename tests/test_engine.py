"""Cross-check the native engine against a small, independent Python minimax."""
import json
import math
import os
from pathlib import Path
import random
import subprocess
import unittest

from game import BOXES, EDGES, FULL, State
from game.reference import geometry, solver
from game.symmetry import MAPS
from tools.fit_time_policy import fit, header

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / 'build' / ('dots.exe' if os.name == 'nt' else 'dots')


def request(rows, *args):
    run = subprocess.run([EXE, *args], input=''.join(json.dumps(row)+'\n' for row in rows),
                         text=True, capture_output=True, timeout=60)
    if run.returncode:
        raise AssertionError(run.stderr)
    result = [json.loads(line) for line in run.stdout.splitlines()]
    if len(result) != len(rows):
        raise AssertionError('Unexpected response count')
    return result


class Engine(unittest.TestCase):
    def test_every_small_board(self):
        for w, h in ((1, 1), (1, 2), (2, 2)):
            value, optimal = solver(w, h)
            edges, boxes = geometry(w, h)
            rows = [dict(w=w, h=h, mask=str(m), own=sum(m & b == b for b in boxes), other=0)
                    for m in range(1 << len(edges))]
            results = request(rows, '--solve', '--proof-extension', 'mixed')
            for m, row in enumerate(results):
                self.assertTrue(row['exact'], (w, h, m))
                self.assertEqual(row['margin'], value(m), (w, h, m))
                self.assertEqual(row['optimal'], optimal(m), (w, h, m))

    def test_full_size_endgames(self):
        rng = random.Random(13)
        states = []
        for _ in range(16):
            m = FULL ^ sum(1 << e for e in rng.sample(range(60), 9))
            completed = sum(m & b == b for b in BOXES)
            states.append(State(m, completed//2, completed-completed//2))
        rows = [s.payload() for s in states]
        exact = request(rows, '--solve', '--proof-extension', 'mixed')
        binary = request(rows, '--solve-binary', '--proof-extension', 'mixed')
        value, optimal = solver()
        for s, result, outcome in zip(states, exact, binary):
            self.assertTrue(result['exact'] and outcome['exact'])
            self.assertEqual(result['margin'], value(s.mask))
            self.assertEqual(result['optimal'], optimal(s.mask))
            if s.own - s.other + value(s.mask) > 0:
                self.assertEqual(outcome['status'], 'win')
                self.assertIn(outcome['winning_move'], result['winning'])
            else:
                self.assertEqual(outcome['status'], 'loss')

    def test_inference_and_move(self):
        rows = [State(m).payload() for m in (0, 255, 65535)]
        predictions = request(rows, '--infer')
        for pred in predictions:
            self.assertEqual(len(pred['logits']), 60)
            self.assertTrue(all(math.isfinite(x) for x in pred['logits']+[pred['win']]))
        results = request([dict(row, visits=16, ms=1000) for row in rows], '--analyze-visits')
        for row, result in zip(rows, results):
            self.assertIn(result['move'], State(int(row['mask'])).legal_actions())

    def test_pass_and_handshake(self):
        line = json.dumps(dict(request=dict(x=-1, y=-1, me=1, scores=[0, 0], **{'pass': 1})))+'\n'
        run = subprocess.run([EXE], input=line*2, text=True, capture_output=True, check=True, timeout=20)
        first, marker, second = run.stdout.splitlines()
        self.assertEqual(marker, '>>>BOTZONE_REQUEST_KEEP_RUNNING<<<')
        for reply in (first, second):
            self.assertEqual(json.loads(reply)['response'], {'x': -1, 'y': -1})

    def test_invalid_requests(self):
        for row in [dict(mask='0?', w=1), dict(mask='16', w=1, h=1), dict(mask='0', own=1)]:
            run = subprocess.run([EXE, '--solve'], input=json.dumps(row)+'\n', text=True,
                                 capture_output=True, timeout=10)
            self.assertEqual(run.returncode, 1)
            self.assertTrue(run.stderr)

    def test_capture_keeps_turn(self):
        state = State()
        for e in (0, 5, 30):
            state, again = state.play(e)
            self.assertFalse(again)
        state, again = state.play(31)
        self.assertTrue(again)
        self.assertEqual((state.own, state.other), (1, 0))
        self.assertEqual(EDGES[31], (2, 1))
        self.assertEqual(len(set(MAPS)), 8)
        with self.assertRaises(ValueError):
            state.play(31)

    def test_time_table(self):
        model = json.loads((ROOT/'tools/time_model.json').read_text(encoding='utf-8'))
        self.assertEqual(header(model, fit(model)),
                         (ROOT/'src/search/time_policy_data.hpp').read_text(encoding='utf-8'))


if __name__ == '__main__':
    unittest.main()

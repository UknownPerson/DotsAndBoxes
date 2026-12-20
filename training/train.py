"""Train a compact s64f-compatible network from user-owned JSONL positions."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from game import BOXES, State
from game.symmetry import MAPS, canonical_state
from .features import chains, describe
from .network import Net


def read_rows(path):
    rows = []
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            r = json.loads(line)
            s = State(int(r['mask']), r['own'], r['other'])
            value = r['value']
            moves = r.get('winning', [])
            move = r.get('move', -1)
            if s.terminal or value not in (0, 1):
                raise ValueError('Expected a nonterminal state with a binary value')
            if move != -1 and move not in s.legal_actions():
                raise ValueError('Illegal teacher action')
            if any(e not in s.legal_actions() for e in moves) or moves and not value:
                raise ValueError('Invalid winning set')
            if move != -1 and moves and move not in moves:
                raise ValueError('Teacher move conflicts with the proven winning set')
            rows.append((s, value, move, set(moves)))
    if not rows:
        raise ValueError(f'No samples in {path}')
    return rows


def encode(rows, device):
    features = []
    for s, value, move, wins in rows:
        state, degree, neighbours, _, _, _ = describe(s.mask, s.own, s.other)
        size, loop = chains(degree, neighbours)
        features.append(([s.mask >> e & 1 for e in range(60)], s.own, s.other, state, size, loop,
                         float(value), move, [e in wins for e in range(60)]))
    return tuple(torch.as_tensor(np.asarray(x), device=device) for x in zip(*features))


def transforms(device):
    edges = torch.tensor(MAPS, device=device)
    index = {mask: i for i, mask in enumerate(BOXES)}
    boxes = torch.tensor([[index[sum(1 << m[e] for e in range(60) if b >> e & 1)]
                           for b in BOXES] for m in MAPS], device=device)
    return edges, edges.argsort(dim=1), boxes.argsort(dim=1)


def loss(net, rows, maps):
    occupied, own, other, state, size, loop, value, move, winning = rows
    forward, back, box_back = maps
    i = torch.randint(8, (len(own),), device=own.device)
    occupied = occupied.gather(1, back[i])
    prediction, logits = net(occupied, own, other, state, size.gather(1, box_back[i]),
                             loop.gather(1, box_back[i]))
    policy = logits.masked_fill(occupied.bool(), -1e4).log_softmax(dim=-1)
    result = F.binary_cross_entropy_with_logits(prediction, value.float())
    # Symmetry must transform both the chosen edge and the entire winning set.
    known = move >= 0
    chosen = forward[i, move.clamp_min(0)]
    result -= .3 * (policy.gather(1, chosen[:, None])[:, 0] * known).sum() / known.sum().clamp_min(1)
    targets = winning.gather(1, back[i])
    known = targets.any(1)
    log_mass = torch.logsumexp(policy.masked_fill(~targets, -1e4), dim=1)
    return result - .15 * (log_mass * known).sum() / known.sum().clamp_min(1)


def calibrate(logits, labels):
    if len(labels.unique()) < 2:
        raise ValueError('Calibration needs both won and lost validation positions')
    params = torch.tensor([1., 0.], device=logits.device, requires_grad=True)
    opt = torch.optim.LBFGS([params], lr=.5, max_iter=100)

    def closure():
        opt.zero_grad()
        objective = F.binary_cross_entropy_with_logits(params[0]*logits + params[1], labels)
        objective.backward()
        return objective

    opt.step(closure)
    if not params.isfinite().all():
        raise ValueError('Non-finite calibration parameters')
    return params.detach().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('train', type=Path)
    parser.add_argument('validation', type=Path)
    parser.add_argument('--out', type=Path, default=Path('build/training'))
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch', type=int, default=32)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=20261129)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error('steps and batch must be positive')
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    train, valid = read_rows(args.train), read_rows(args.validation)
    keys = {canonical_state(row[0])[0] for row in train}
    if any(canonical_state(row[0])[0] in keys for row in valid):
        parser.error('Training and validation positions overlap under board symmetries')
    data = encode(train, args.device)
    val = encode(valid, args.device)
    maps = transforms(args.device)
    net = Net(64, 4, 4).to(args.device)
    net.state_mean.copy_(data[3].mean(0))
    std = data[3].std(0, unbiased=False)
    net.state_scale.copy_(torch.where(std > 1e-6, std, 1.))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.05)
    best = math.inf
    for step in range(1, args.steps+1):
        idx = torch.randint(len(train), (args.batch,), device=args.device)
        objective = loss(net, [x[idx] for x in data], maps)
        if not objective.isfinite():
            raise ValueError('Non-finite loss')
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optimizer.step()
        if step % 250 and step != args.steps:
            continue
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(*(v[i:i+args.batch] for v in val[:6]))[0]
                                for i in range(0, len(valid), args.batch)])
            brier = (logits.sigmoid()-val[6]).square().mean().item()
        net.train()
        print(f'Step {step}  loss {objective.item():.4f}  validation Brier {brier:.4f}')
        if brier < best:
            best = brier
            platt = calibrate(logits, val[6].float())
            args.out.mkdir(parents=True, exist_ok=True)
            torch.save(dict(state=net.state_dict(), width=64, depth=4, heads=4, edges_only=False),
                       args.out/'s64f.pt')
            report = dict(platt=platt, validation_brier_before_calibration=brier, step=step, seed=args.seed)
            (args.out/'s64f.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

"""Board geometry and policy/value network used for s64f."""
import torch
from torch import nn
from torch.nn import functional as F

from game import BOXES, EDGES


def geometry(edges_only=False):
    box_edges = [[e for e in range(60) if box >> e & 1] for box in BOXES]
    edge_boxes = torch.full((60, 2), 25)
    for e in range(60):
        found = [b for b, box in enumerate(BOXES) if box >> e & 1]
        edge_boxes[e, :len(found)] = torch.tensor(found)
    points = [None]+[EDGES[e] for e in range(60)]
    points += [tuple(sum(EDGES[e][axis] for e in row)//4 for axis in (0, 1)) for row in box_edges]
    kinds = [0]+[1]*60+([] if edges_only else [2]*25)
    rel = torch.zeros(len(kinds), len(kinds), dtype=torch.long)
    for i in range(len(kinds)):
        for j in range(len(kinds)):
            if not kinds[i] or not kinds[j]:
                rel[i, j] = 4*441+kinds[i]*3+kinds[j]
            else:
                dx, dy = points[j][0]-points[i][0], points[j][1]-points[i][1]
                rel[i, j] = ((kinds[i]-1)*2+kinds[j]-1)*441+(dx+10)*21+dy+10
    horizontal = torch.tensor([x % 2 for x, _ in EDGES], dtype=torch.float32)
    return torch.tensor(box_edges), edge_boxes, horizontal, rel


class Block(nn.Module):
    """Pre-norm attention and GELU feed-forward; only fused kernels (this GPU is memory-bandwidth bound)."""
    def __init__(self, width, heads, hidden):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(4*441+9, heads))
        self.norm2 = nn.LayerNorm(width)
        self.up = nn.Linear(width, hidden)
        self.down = nn.Linear(hidden, width)

    def forward(self, x, rel):
        batch, tokens, width = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(batch, tokens, 3, self.heads, width//self.heads).permute(2, 0, 3, 1, 4)
        bias = F.embedding(rel, self.bias).permute(2, 0, 1)[None]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x+self.out(attended.transpose(1, 2).reshape(batch, tokens, width))
        return x+self.down(F.gelu(self.up(self.norm2(x)), approximate='tanh'))


class Net(nn.Module):
    def __init__(self, width, depth, heads, edges_only=False):
        super().__init__()
        box_edges, edge_boxes, horizontal, rel = geometry(edges_only)
        self.edges_only = edges_only
        self.register_buffer('box_edges', box_edges)
        self.register_buffer('edge_boxes', edge_boxes)
        self.register_buffer('horizontal', horizontal)
        self.register_buffer('rel', rel)
        self.edge_in = nn.Linear(19 if edges_only else 13, width)
        if edges_only:
            self.broadcast = nn.Linear(31+32+4, width)
        else:
            self.box_in = nn.Linear(10, width)
        self.global_in = nn.Linear(31+32+4, width)
        self.register_buffer('state_mean', torch.zeros(32))
        self.register_buffer('state_scale', torch.ones(32))
        self.position = nn.Parameter(torch.randn(len(rel), width)*.02)
        self.blocks = nn.ModuleList(Block(width, heads, 2*width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.value = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))
        self.policy = nn.Linear(width, 1)

    def forward(self, occupied, own, other, state, size, loop):
        batch = occupied.shape[0]
        counts = occupied.long()[:, self.box_edges].sum(-1)
        adjacent = F.pad(counts, (0, 1))[:, self.edge_boxes]
        valid = self.edge_boxes < 25
        low = torch.where(valid, adjacent, 9).amin(-1)
        high = torch.where(valid, adjacent, -1).amax(-1)
        boundary = (valid.sum(-1) == 1).float()
        edge = torch.cat([occupied.float()[..., None], self.horizontal.expand(batch, 60)[..., None],
                          boundary.expand(batch, 60)[..., None], F.one_hot(low, 5).float(),
                          F.one_hot(high, 5).float()], -1)
        drawn = occupied.float().sum(-1)
        own, other = own.long().clamp(0, 12), other.long().clamp(0, 12)
        scalars = torch.stack([own/13, other/13, (own-other)/13, drawn/60, (60-drawn)/60], 1)
        parity = F.one_hot((60-drawn.long()) % 4, 4).float()
        score = torch.cat([scalars, F.one_hot(own, 13).float(), F.one_hot(other, 13).float(),
                           (state-self.state_mean)/self.state_scale, parity], 1)
        size = size.long()
        box = torch.cat([F.one_hot(counts, 5).float(),
                         torch.stack([size/10, loop.float(), (size == 1).float(), (size == 2).float(),
                                      (size >= 3).float()], -1)], -1)
        if self.edges_only:
            around = F.pad(size, (0, 1))[:, self.edge_boxes]
            closed = F.pad(loop.long(), (0, 1))[:, self.edge_boxes]
            chain = torch.stack([around.amax(-1)/10, around.sum(-1)/10, closed.sum(-1).float(),
                                 (around == 1).sum(-1).float(), (around == 2).sum(-1).float(),
                                 (around >= 3).sum(-1).float()], -1)
            tokens = self.edge_in(torch.cat([edge, chain], -1))+self.broadcast(score)[:, None]
            x = torch.cat([self.global_in(score)[:, None], tokens], 1)+self.position
        else:
            x = torch.cat([self.global_in(score)[:, None], self.edge_in(edge), self.box_in(box)], 1)+self.position
        for block in self.blocks:
            x = block(x, self.rel)
        x = self.norm(x)
        return self.value(x[:, 0])[:, 0], self.policy(x[:, 1:61])[..., 0]

"""Compare independent and attention-based tabular scorers with the same listwise loss."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ranking.idcg_poisson import group_data
from ranking.improvements import arrays, as_of, load, np, pl, prepare, sizes
from ranking.pctr_blend import SPLITS
from ranking.text_gaps import build_train

class Ranker(nn.Module):
    def __init__(self, features, attention):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(features, 64), nn.GELU(), nn.LayerNorm(64))
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True) if attention else None
        self.norm = nn.LayerNorm(64) if attention else None
        self.score = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, features, real):
        hidden = self.encode(features)
        if self.attention is not None:
            context, _ = self.attention(hidden, hidden, hidden, key_padding_mask=~real, need_weights=False)
            hidden = self.norm(hidden + context)
        return self.score(hidden).squeeze(-1).masked_fill(~real, -1e9)

def transformed(train, valid):
    x, names = arrays(train)
    vx, _ = arrays(valid)
    for i, name in enumerate(names):
        if name in ('category', 'location_id'):
            x[:, i] = 0
            vx[:, i] = 0
    sample = x[::17]
    median = np.nan_to_num(np.nanmedian(sample, axis=0), nan=0)
    lo, hi = np.nanpercentile(sample, [5, 95], axis=0)
    scale = np.nan_to_num(hi - lo, nan=1).clip(1e-5)
    def full(values):
        missing = ~np.isfinite(values)
        normalized = np.where(missing, 0, (values - median) / scale).clip(-8, 8)
        return torch.from_numpy(np.concatenate([normalized, missing], axis=1).astype(np.float32))
    return full(x), full(vx)

def batches(groups, selected, rng=None):
    order = np.flatnonzero(selected)
    if rng is not None:
        rng.shuffle(order)
    chunks = []
    for edge in (16, 32, 64, 128, 256, 512, np.inf):
        current = order[groups[order] <= edge]
        order = order[groups[order] > edge]
        for start in range(0, len(current), 96):
            chunks.append(current[start:start + 96])
    if rng is not None:
        rng.shuffle(chunks)
    for queries in chunks:
        start = np.r_[0, np.cumsum(groups[:-1])]
        offsets = np.arange(groups[queries].max())
        mask = offsets[None, :] < groups[queries, None]
        rows = np.where(mask, start[queries, None] + offsets, 0)
        yield torch.from_numpy(rows), torch.from_numpy(mask)

def train_predict(train, valid, attention):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    x, vx = transformed(train, valid)
    groups, _, labels, _, ideal = group_data(train)
    valid_groups = sizes(valid)
    y = torch.from_numpy(labels.copy()).float()
    model = Ranker(x.shape[1], attention)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for _ in range(5):
        model.train()
        for ids, mask in batches(groups, ideal > 0, rng):
            gains = y[ids] * mask
            distribution = gains / gains.sum(dim=1, keepdim=True)
            logits = model(x[ids], mask)
            loss = -(distribution * logits.log_softmax(dim=1)).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    model.eval()
    output = np.empty(len(valid), dtype=np.float32)
    with torch.inference_mode():
        for ids, mask in batches(valid_groups, np.ones(len(valid_groups), dtype=bool)):
            output[ids[mask].numpy()] = model(vx[ids], mask)[mask].numpy()
    return output

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    frame = prepare(load(args.data / 'train.csv.gz'))
    with args.output.open('x') as out:
        for day, gap in SPLITS:
            past, train = build_train(frame, day - gap)
            valid = as_of(frame.filter(pl.col('day') == day), past)
            _, starts, labels, dcg, ideal = group_data(valid)
            active = ideal > 0
            contacts = np.maximum.reduceat(labels, starts) == 3
            metrics = {}
            for name in ('mlp', 'attention'):
                print(day, gap, name, flush=True)
                scores = train_predict(train, valid, attention=name == 'attention')
                if not np.isfinite(scores).all():
                    raise ValueError(f'Non-finite {name} predictions')
                values = dcg(scores) / np.where(active, ideal, 1)
                metrics[name] = dict(ndcg=float(values[active].mean()), contact_ndcg=float(values[contacts].mean()))
            row = dict(day=day, gap=gap, metrics=metrics)
            print(json.dumps(row), file=out, flush=True)
            print(row, flush=True)

if __name__ == '__main__':
    main()

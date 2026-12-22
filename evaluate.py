"""Evaluate semantic prediction and retrieval against tag-derived validation targets."""
import argparse
import csv
from pathlib import Path

import torch
from match import SCHEMA, catalog
from neural import Predictor, decode
from finetune import Photos, load, normalize


def distances(a, b):
    costs = []
    for i, (n, weight, ordered) in enumerate(SCHEMA.values()):
        error = (a[..., i]-b[..., i]).abs()
        costs.append(weight * (error/(n-1) if ordered else (error != 0).float()))
    return torch.stack(costs, -1)


def metrics(pred, truth, assets):
    terms = distances(pred, truth)
    row = {'cost': terms.sum(-1).mean().item()}
    for i, (name, (_, weight, ordered)) in enumerate(SCHEMA.items()):
        d = (terms[:, i] / weight).mean().item()
        row[name + ('_mae' if ordered else '_acc')] = d if ordered else 1-d
    # Keep all ties for the best reference match. Predictions break ties by catalog key.
    def scores(x):
        return distances(x[:, None], assets[None]).sum(-1)
    ref = scores(truth)
    chosen = scores(pred).argsort(stable=True)[:, :5]
    selected = ref.gather(1, chosen)
    optimum = ref.amin(dim=1, keepdim=True)
    for k in (1, 5):
        correct = (selected[:, :k] <= optimum+1e-5).any(1)
        row[f'hit{k}'] = correct.float().mean().item()
    return row


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("validation", type=Path)
    p.add_argument("--out", type=Path, default=Path('runs/nesy'))
    p.add_argument("--six-level-side", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    train = Photos(args.train, args.six_level_side)
    val = Photos(args.validation, args.six_level_side)
    if {p.stem for p, _ in train.rows} & {p.stem for p, _ in val.rows}:
        raise ValueError("Overlapping image IDs")
    inputs, truth = load(args.validation, args.six_level_side, args.workers, args.device)
    assets = torch.tensor([r[2] for r in sorted(catalog())], device=args.device)
    y = torch.tensor([t for _, t in train.rows], device=args.device)
    baseline = torch.stack([y[:, i].median() if ordered else y[:, i].mode().values
                            for i, (_, _, ordered) in enumerate(SCHEMA.values())])
    rows = [dict(model='constant', count=len(val), **metrics(baseline.expand_as(truth), truth, assets))]
    model = Predictor().to(args.device, memory_format=torch.channels_last).eval()
    paths = sorted(args.out.glob('epoch-*.pt'))
    if not paths:
        raise FileNotFoundError('No epoch checkpoints')
    for path in paths:
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        pred = torch.cat([decode(model(normalize(batch))) for batch in inputs.split(128)])
        row = dict(model=path.stem, count=len(val), **metrics(pred, truth, assets))
        rows.append(row)
        print(path.name, row['cost'], row['hit1'], row['hit5'], flush=True)
    with (args.out/'validation.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()

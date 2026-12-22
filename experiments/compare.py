"""Evaluate the two frozen heads on one manifest and prepare private VLM pairs."""
import argparse
import csv
import json
from pathlib import Path

import torch

from experiments.finetune import Photos, load, normalize
from match import catalog
from neural import DirectPredictor, decode, distances, load_model


def summarize(costs, ids):
    selected = costs.gather(1, ids)
    optimal = costs.amin(1, keepdim=True)
    stats = {}
    for k in (1, 5):
        stats[f'hit{k}'] = (selected[:, :k] <= optimal + 1e-5).any(1).float().mean().item()
        stats[f'mean_cost{k}'] = selected[:, :k].mean().item()
    return stats


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split', type=Path)
    p.add_argument('--tags', type=Path, default=Path('runs/nesy/epoch-08.pt'))
    p.add_argument('--direct', type=Path, default=Path('runs/direct/epoch-08.pt'))
    p.add_argument('--pairs', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--six-level-side', action='store_true')
    args = p.parse_args()
    rows = sorted(catalog())
    keys = [f'{group}/{item}' for group, item, _ in rows]
    assets = torch.tensor([r[2] for r in rows], device=args.device)
    data = Photos(args.split, args.six_level_side)
    x, y = load(args.split, args.six_level_side, 4, args.device)
    tag = load_model(args.tags, args.device).to(memory_format=torch.channels_last)
    direct = DirectPredictor(len(rows))
    direct.load_state_dict(torch.load(args.direct, map_location='cpu', weights_only=True))
    direct.to(args.device, memory_format=torch.channels_last).eval()
    points, logits = [], []
    for batch in x.split(128):
        inputs = normalize(batch)
        points.append(decode(tag(inputs)))
        logits.append(direct(inputs)['asset'])
    cost = distances(torch.cat(points)[:, None], assets[None]).sum(-1)
    tags = cost.argsort(stable=True)[:, :5]
    classes = torch.cat(logits).argsort(descending=True, stable=True)[:, :5]
    ref = distances(y[:, None], assets[None]).sum(-1)
    print(json.dumps(dict(n=len(data), tag=summarize(ref, tags), direct=summarize(ref, classes),
                          identical=int((tags[:, 0] == classes[:, 0]).sum()))))
    args.pairs.parent.mkdir(parents=True, exist_ok=True)
    with args.pairs.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image', 'tag', 'direct'])
        for (photo, _), t, d in zip(data.rows, tags[:, 0].tolist(), classes[:, 0].tolist()):
            writer.writerow([photo.resolve(), keys[t], keys[d]])


if __name__ == '__main__':
    main()

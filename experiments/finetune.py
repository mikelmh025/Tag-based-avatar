"""Fine-tune the nine NeSy heads and their ImageNet encoder on a private CSV."""
import argparse
import csv
import math
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import pil_to_tensor

from match import SCHEMA, validate, catalog
from neural import Predictor, DirectPredictor, distances, loss


class Photos(Dataset):
    def __init__(self, path, six_levels=False):
        self.rows = []
        with path.open() as f:
            for row in csv.DictReader(f):
                tags = [int(row[k]) for k in SCHEMA]
                if six_levels:
                    # The archived human responses span 0..5. Keep the continuous fraction.
                    tags[3] *= 4/5
                self.rows.append((path.parent / row['image'], validate(tags)))
        if not self.rows:
            raise ValueError("Empty manifest")

    def __getitem__(self, i):
        file, tags = self.rows[i]
        with Image.open(file) as im:
            pixel = im.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
            return pil_to_tensor(pixel), torch.tensor(tags, dtype=torch.float32)

    def __len__(self):
        return len(self.rows)


def load(path, six_levels, workers, device):
    data = Photos(path, six_levels)
    x = torch.empty(len(data), 3, 224, 224, dtype=torch.uint8, device=device,
                    memory_format=torch.channels_last)
    y = torch.empty(len(data), len(SCHEMA), device=device)
    i = 0
    for pixels, tags in DataLoader(data, 128, num_workers=workers):
        x[i:i+len(tags)] = pixels
        y[i:i+len(tags)] = tags
        i += len(tags)
    return x, y


def normalize(x, augment=False):
    x = x.float()/255
    if augment:
        # Small brightness and contrast changes preserve the left/right labels.
        def draw():
            return torch.rand((len(x),1,1,1), device=x.device)*.2+.9
        x = (((x-.5)*draw()+.5)*draw()).clamp(0, 1)
    mean = x.new_tensor([.485,.456,.406]).view(1,3,1,1)
    std = x.new_tensor([.229,.224,.225]).view(1,3,1,1)
    return (x-mean)/std


def direct_targets(tags, assets):
    """Break equal minimum costs in sorted (collection, item) order."""
    costs = distances(tags[:, None], assets[None]).sum(-1)
    return (costs <= costs.amin(1, keepdim=True) + 1e-5).long().argmax(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--direct', action='store_true', help='Classify sorted catalog IDs instead of tags')
    p.add_argument('--six-level-side', action='store_true')
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    args.out = args.out or Path('runs/direct' if args.direct else 'runs/nesy')
    args.out.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(args.seed)
    if args.direct:
        assets = torch.tensor([r[2] for r in sorted(catalog())], device=args.device)
        net = DirectPredictor(len(assets), pretrained=True)
    else:
        net = Predictor(True)
    net.to(device=args.device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW([{'params': net.encoder.parameters(), 'lr': .00008},
                             {'params': net.heads.parameters(), 'lr': .001}], weight_decay=.01)
    x, y = load(args.train, args.six_level_side, args.workers, args.device)
    if args.direct:
        y = direct_targets(y, assets)
    print('Loaded', len(y), 'images', flush=True)
    batches = math.ceil(len(x)/args.batch)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[.00008,.001], epochs=args.epochs, steps_per_epoch=batches,
        pct_start=.15, cycle_momentum=False)
    amp = args.device.startswith('cuda') and torch.cuda.is_bf16_supported()
    for epoch in range(1, args.epochs+1):
        start = time.monotonic()
        total = torch.zeros((), device=args.device)
        for ids in torch.randperm(len(x), device=args.device).split(args.batch):
            inputs = normalize(x[ids], True).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                outputs = net(inputs)
            if args.direct:
                objective = torch.nn.functional.cross_entropy(outputs['asset'].float(), y[ids])
            else:
                objective = loss({k:v.float() for k,v in outputs.items()}, y[ids])
            objective.backward()
            opt.step()
            scheduler.step()
            total += objective.detach()*len(ids)
        if not total.isfinite():
            raise FloatingPointError("Non-finite training loss")
        print(epoch, total.item()/len(x), round(time.monotonic()-start, 1), flush=True)
        torch.save(net.state_dict(), args.out/f'epoch-{epoch:02d}.pt')


if __name__ == '__main__':
    main()

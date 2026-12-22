"""Optional ResNet-50 tag predictor for user-supplied, licensed images."""
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

from match import SCHEMA, catalog, rank, validate


class Predictor(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.encoder = models.resnet50(weights=weights)
        self.encoder.fc = nn.Identity()
        self.heads = nn.ModuleDict({k: nn.Linear(2048, 1 if ordered else n)
                                    for k, (n, _, ordered) in SCHEMA.items()})

    def forward(self, x):
        features = self.encoder(x)
        return {k: head(features) for k, head in self.heads.items()}


class DirectPredictor(Predictor):
    """Use the same encoder initialization as Predictor, then replace its heads."""

    def __init__(self, classes, pretrained=False):
        super().__init__(pretrained)
        self.heads = nn.ModuleDict({'asset': nn.Linear(2048, classes)})


def distances(a, b):
    costs = []
    for i, (n, weight, ordered) in enumerate(SCHEMA.values()):
        error = (a[..., i]-b[..., i]).abs()
        costs.append(weight * (error/(n-1) if ordered else (error != 0).float()))
    return torch.stack(costs, -1)


def loss(outputs, targets):
    terms = []
    for i, (key, (n, _, ordered)) in enumerate(SCHEMA.items()):
        pred = outputs[key]
        if ordered:
            terms.append(F.mse_loss(pred[:, 0].sigmoid(), targets[:, i]/(n-1)))
        else:
            terms.append(F.cross_entropy(pred, targets[:, i].long()))
    return sum(terms)


def decode(outputs):
    return torch.stack([outputs[k][:, 0].sigmoid()*(n-1) if ordered else outputs[k].argmax(1)
                        for k, (n, _, ordered) in SCHEMA.items()], 1)


def load_model(checkpoint, device="cpu"):
    model = Predictor()
    if Path(checkpoint).suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(checkpoint))
    else:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def image(path, training):
    aug = [transforms.ColorJitter(.1, .1, .1), transforms.RandomRotation(5)] if training else []
    transform = transforms.Compose([transforms.Resize((224, 224)), *aug, transforms.ToTensor(),
                                    transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    with Image.open(path) as im:
        return transform(im.convert("RGB"))


class Images(Dataset):
    def __init__(self, path):
        with path.open() as f:
            self.rows = [(path.parent/r["image"], validate([int(r[k]) for k in SCHEMA]))
                         for r in csv.DictReader(f)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, tags = self.rows[i]
        return image(path, True), torch.tensor(tags)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", type=Path)
    mode.add_argument("--predict", type=Path)
    p.add_argument("--checkpoint", type=Path, default=Path("tags.pt"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.manual_seed(0)
    if args.train:
        if args.checkpoint.suffix == ".safetensors":
            p.error("Use a .pt training checkpoint and export it separately.")
        net = Predictor(not args.scratch).to(args.device)
        loader = DataLoader(Images(args.train), batch_size=args.batch, shuffle=True)
        opt = torch.optim.Adam(net.parameters(), lr=.001)
        for epoch in range(args.epochs):
            total = 0.
            for x, y in loader:
                opt.zero_grad(set_to_none=True)
                objective = loss(net(x.to(args.device)), y.to(args.device))
                objective.backward()
                opt.step()
                total += objective.item()*len(x)
            print(epoch+1, total/len(loader.dataset))
            torch.save(net.state_dict(), args.checkpoint)
    else:
        net = load_model(args.checkpoint, args.device)
        with torch.no_grad():
            query = decode(net(image(args.predict, False)[None].to(args.device)))[0].tolist()
        print(dict(zip(SCHEMA, query)))
        for result in rank(query, catalog()):
            print(result)


if __name__ == "__main__":
    main()

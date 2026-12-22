"""Filter validation photos against train with file hashes and a low-resolution pixel check."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def signature(path):
    digest = sha256(path.read_bytes()).digest()
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR))
    return digest, pixels.reshape(-1)


def signatures(path, device):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    with ThreadPoolExecutor(8) as pool:
        keys, pixels = zip(*pool.map(signature, (path.parent / r["image"] for r in rows)))
    return rows, keys, torch.tensor(np.stack(pixels), device=device, dtype=torch.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('train', type=Path)
    p.add_argument('validation', type=Path)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output', default='filtered.csv')
    args = p.parse_args()
    out = args.validation.with_name(args.output)
    if out.resolve() in (args.train.resolve(), args.validation.resolve()):
        p.error("Choose a separate output file")
    _, train_keys, ref = signatures(args.train, args.device)
    rows, keys, query = signatures(args.validation, args.device)
    print('Training rows, unique hashes:', len(ref), len(set(train_keys)))
    shared = set(keys) & set(train_keys)
    print('Validation rows, shared hashes:', len(rows), len(shared))
    # Reject near-identical JPEG encodings with <= 2 intensity levels RMS error.
    limit = 2 * ref.size(1)**.5
    torch.set_float32_matmul_precision("highest")
    train_near = torch.cat([torch.cdist(q, ref).amin(1) for q in query.split(128)]) <= limit
    duplicates = torch.cdist(query, query).tril(-1)
    val_near = ((duplicates <= limit).tril(-1)).any(1)
    reject = (train_near | val_near).tolist()
    keep = [r for i,r in enumerate(rows) if not reject[i] and keys[i] not in shared]
    print('Train matches, within-validation repeats, kept:', train_near.sum().item(),
          val_near.sum().item(), len(keep))
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(keep)


if __name__ == '__main__':
    main()

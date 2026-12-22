"""Export a single trained checkpoint and verify that its predictions round-trip."""
import argparse
from pathlib import Path

from safetensors.torch import save_file
import torch

from neural import decode, load_model


@torch.inference_mode()
def export(checkpoint, out):
    model = load_model(checkpoint)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()},
              str(out), metadata={"format": "pt", "architecture": "resnet50-hairstyle-tags"})
    restored = load_model(out)
    x = torch.linspace(-1, 1, 3 * 224 * 224).reshape(1, 3, 224, 224)
    torch.testing.assert_close(decode(model(x)), decode(restored(x)), rtol=0, atol=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, default=Path('model.safetensors'))
    args = parser.parse_args()
    if args.out.suffix != '.safetensors' or args.out.exists():
        parser.error("Choose a new .safetensors path")
    export(args.checkpoint, args.out)

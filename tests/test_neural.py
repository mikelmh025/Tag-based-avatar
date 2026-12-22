"""Optional PyTorch tests. All inputs here are synthetic."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("torch") and find_spec("torchvision"), "requires PyTorch and torchvision")
class PredictionTests(unittest.TestCase):
    def test_exact_and_displaced_match(self):
        import torch
        from experiments.evaluate import metrics
        a = torch.zeros((1, 9))
        b = a.clone()
        b[0, 5] = 1
        assets = torch.cat((a,b), 0)
        exact = metrics(a, a, assets)
        self.assertEqual((exact["hit1"],exact["cost"]), (1,0))
        mismatch = metrics(a, b, assets)
        self.assertEqual((mismatch["hit1"],mismatch["hit5"],mismatch["cost"]), (0,1,5))

    def test_legacy_scale(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from experiments.finetune import Photos
        from match import SCHEMA
        with TemporaryDirectory() as folder:
            path = Path(folder)/"labels.csv"
            path.write_text("image,"+",".join(SCHEMA)+"\nx.png,1,2,3,5,0,0,0,0,0\n")
            self.assertEqual(Photos(path, True).rows[0][1][3], 4)
            with self.assertRaises(ValueError):
                Photos(path, False)

    def test_all_heads_receive_gradients(self):
        import torch
        from neural import loss, decode
        from match import SCHEMA
        out = {k: torch.zeros(2,1 if ordered else n,requires_grad=True)
               for k,(n,_,ordered) in SCHEMA.items()}
        loss(out, torch.zeros(2,9)).backward()
        self.assertTrue(all(v.grad.abs().sum() > 0 for v in out.values()))
        self.assertEqual(decode(out).shape, (2,9))

import importlib.util
from pathlib import Path
import py_compile
import unittest
import numpy as np

from remsf_ecg.evaluation.specificity import self_test as roc_self_test
from remsf_ecg.preprocessing.apg import physical_gate
from remsf_ecg.preprocessing.signal import apply_input

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from remsf_ecg.losses.opal import OPAL, ce_parts, opal_parts
    from remsf_ecg.models import build, fold


def _synthetic_clean_ecg_mv(fs: int = 360, seconds: int = 10) -> np.ndarray:
    t = np.arange(fs * seconds, dtype=np.float64) / fs
    sig = 0.04 * np.sin(2.0 * np.pi * 0.25 * t)
    for beat in np.arange(0.4, seconds, 0.8):
        for offset, width, height in [
            (-0.15, 0.030, 0.12),
            (-0.03, 0.010, -0.20),
            (0.00, 0.012, 1.00),
            (0.03, 0.014, -0.27),
            (0.24, 0.050, 0.30),
        ]:
            sig += height * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
    return sig.astype(np.float32)


class TestReMSFNetCore(unittest.TestCase):
    def test_all_python_sources_compile(self):
        pkg_root = Path(__file__).resolve().parents[1] / "remsf_ecg"
        py_files = sorted(pkg_root.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for p in py_files:
            py_compile.compile(str(p), doraise=True)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for model and loss tests")
    def test_parameter_counts_and_folding_equivalence(self):
        torch.manual_seed(0)
        wave = _synthetic_clean_ecg_mv()
        x = torch.from_numpy(apply_input(np.stack([wave, wave[::-1]])))[:, None, :]

        remsf = build("ReMSF-Net", stage=3, seed=1)
        self.assertEqual(sum(p.numel() for p in remsf.parameters()), 71316)

        remsf.eval()
        with torch.no_grad():
            y_train_graph = remsf(x)
            remsf_folded = fold(remsf)
            self.assertEqual(sum(p.numel() for p in remsf_folded.parameters()), 63184)
            y_folded = remsf_folded(x)

        self.assertEqual(tuple(y_folded.shape), (2, 4))
        max_diff = float((y_train_graph - y_folded).abs().max().item())
        self.assertLess(max_diff, 1e-5, f"Folding mismatch: {max_diff}")

        expected_deploy = {
            "CMS-Net": 63008,
            "EPC-Pre": 64112,
            "EPC-Post": 64112,
            "InceptionTime-1D-Tiny": 79204,
        }
        for name, expected in expected_deploy.items():
            m = build(name, stage=3, seed=1).eval()
            deployed = fold(m)
            self.assertEqual(sum(p.numel() for p in deployed.parameters()), expected, name)
            with torch.no_grad():
                out = deployed(x)
            self.assertEqual(tuple(out.shape), (2, 4))
            self.assertTrue(torch.isfinite(out).all())

    @unittest.skipUnless(HAS_TORCH, "PyTorch is required for model and loss tests")
    def test_opal_and_ce_backward(self):
        torch.manual_seed(1)
        logits = torch.randn(16, 4, requires_grad=True)
        labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 0, 1, 2], dtype=torch.long)
        weights = torch.ones(16, dtype=torch.float32)

        rhy, qual = opal_parts(logits, labels, weights, head="joint", cfg=OPAL)
        total = rhy + qual
        self.assertTrue(torch.isfinite(total).item())
        total.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())

        logits_ce = logits.detach().clone().requires_grad_(True)
        rhy_ce, qual_ce = ce_parts(logits_ce, labels, weights, head="joint")
        (rhy_ce + qual_ce).backward()
        self.assertTrue(torch.isfinite(logits_ce.grad).all().item())

    def test_apg_and_standardization(self):
        clean = _synthetic_clean_ecg_mv()
        self.assertTrue(physical_gate(clean))

        flatline = np.zeros(3600, dtype=np.float32)
        self.assertFalse(physical_gate(flatline))

        railed = clean.copy()
        railed[800:950] = 12.0
        self.assertFalse(physical_gate(railed))

        step = clean.copy()
        step[1500:] += 4.0
        self.assertFalse(physical_gate(step))

        normed = apply_input(clean)
        self.assertEqual(normed.shape, (3600,))
        self.assertTrue(np.isfinite(normed).all())
        self.assertAlmostEqual(float(np.mean(normed)), 0.0, places=4)
        self.assertAlmostEqual(float(np.std(normed)), 1.0, places=3)

        batch = apply_input(np.stack([clean, clean[::-1]]))
        self.assertEqual(batch.shape, (2, 3600))

    def test_specificity_floor_roc(self):
        roc_self_test()


if __name__ == "__main__":
    unittest.main()

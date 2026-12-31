"""Offline checks with synthetic CPU inputs and archived score tables only."""
import json
import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.ds_glan import DS_GLAN
from models.ds_pfnet import DualPriorPhysicsNet
from utils.dcp import reconstruct_physics
from utils.losses import DehazingCompoundLoss
from utils.metrics import MetricSuite
from utils.protocol import ROOT, TEST_IDS, save_report, summarize, training_ids


class ProtocolTests(unittest.TestCase):
    def test_split(self):
        ids = [f"{i:02d}" for i in range(1, 56)]
        train = training_ids(ids)
        self.assertEqual(len(train), 44)
        self.assertTrue(set(train).isdisjoint(TEST_IDS))
        for invalid in (ids[:-1], ids[1:], ids + ["12"]):
            with self.assertRaises(ValueError):
                training_ids(invalid)

    def test_archived_arithmetic(self):
        for suffix, key, expected in [("", "DS-GLAN (Ours)", 9.47), ("_new", "Ours", 13.45)]:
            archive = ROOT / f"benchmark_results_dense_haze{suffix}.json"
            data = json.loads(archive.read_text(encoding="utf8"))
            self.assertEqual(data["test_scenes"], list(TEST_IDS))
            means = summarize(data["per_scene"])
            for method, scores in data["averages"].items():
                for metric, value in scores.items():
                    self.assertAlmostEqual(means[method][metric], value, places=10)
            self.assertEqual(round(means[key]["PSNR"], 2), expected)

    def test_incomplete_metrics(self):
        rows = [{"scene_id": sid, "model": {"VSI": 1.0}} for sid in TEST_IDS]
        rows[0]["model"]["VSI"] = math.nan
        self.assertIsNone(summarize(rows)["model"]["VSI"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])

    def test_report_serialization(self):
        rows = [{"scene_id": sid, "model": {"PSNR": 20.0, "DISTS": math.nan}}
                for sid in TEST_IDS]
        with patch("pathlib.Path.write_text") as write, patch("builtins.print"):
            save_report(ROOT / "runs" / "synthetic", "synthetic", rows)
        report = json.loads(write.call_args.args[0])
        self.assertIsNone(report["per_scene"][0]["model"]["DISTS"])
        self.assertEqual(report["averages"]["model"], {"PSNR": 20.0, "DISTS": None})

    def test_inversion_and_metrics(self):
        clear = np.linspace(0, 1, 9 * 9 * 3).reshape(9, 9, 3)
        air = np.array([0.7, 0.8, 0.9])
        t = np.full((9, 9), 0.4)
        hazy = clear * t[..., None] + air * (1 - t[..., None])
        np.testing.assert_allclose(reconstruct_physics(hazy, air, t), clear, atol=1e-6)
        suite = MetricSuite(device="cpu", metrics=("PSNR", "SSIM"))
        self.assertEqual(suite.compute(clear, clear), {"PSNR": math.inf, "SSIM": 1.0})
        with self.assertRaises(ValueError):
            suite.compute(clear, clear[:1])

    @torch.no_grad()
    def test_model_contracts(self):
        h = torch.full((1, 3, 33, 47), 0.6, device="cpu")
        t = torch.full_like(h[:, :1], 0.5)
        a = torch.full_like(h[:, :, :1, :1], 0.8)
        glan = DS_GLAN(pretrained=False).eval()(h, t)
        self.assertEqual(glan["A_pred"].shape, h.shape)
        with patch("utils.losses.VGGPerceptualLoss", side_effect=AssertionError):
            criterion = DehazingCompoundLoss(lambda_perceptual=0)
            loss, _ = criterion(glan, h, h, t, a.expand_as(h))
            self.assertTrue(torch.isfinite(loss))
        net = DualPriorPhysicsNet(pretrained=False).eval()
        out = net(h, 1 - 0.95 * t, t, a)
        torch.testing.assert_close(out["I_dcp"], torch.full_like(h, 0.4))
        for key, lo, hi in [("T_pred", .12, .98), ("A_pred", .15, 1),
                            ("gamma", 0, 1), ("I_final", 0, 1)]:
            value = out[key]
            self.assertEqual(value.shape, t.shape if key == "T_pred" else h.shape)
            self.assertTrue(((value >= lo) & (value <= hi)).all())
        gate = out["gamma"]
        blend = gate * out["I_phys"] + (1 - gate) * out["I_dcp"] + out["delta_i"]
        torch.testing.assert_close(out["I_final"], blend.clamp(0, 1))

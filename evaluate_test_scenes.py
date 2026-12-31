import argparse
from pathlib import Path
import cv2
import numpy as np
import torch

from models.ds_glan import DS_GLAN
from utils.dcp import estimate_atmospheric_light_dcp
from utils.metrics import MetricSuite

from utils.protocol import ROOT, TEST_IDS, new_run, save_report


def main():
    parser = argparse.ArgumentParser(description="Evaluate a DS-GLAN state dict")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "checkpoints" / "ds_glan_dense_haze_best.pth")
    ckpt_path = parser.parse_args().checkpoint
    if not ckpt_path.is_file():
        parser.error("Supply --checkpoint with a DS-GLAN state dict from run_full_benchmark.py")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading trained DS-GLAN on {device.upper()}...", flush=True)

    ds_model = DS_GLAN(pretrained=False).to(device)
    ds_model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    ds_model.eval()

    hazy_dir = ROOT / "data" / "Dense-Haze" / "hazy"
    gt_dir = ROOT / "data" / "Dense-Haze" / "GT"

    test_ids = TEST_IDS
    run = new_run("DS-GLAN-eval")
    vis_dir = run / "benchmark_visuals"
    vis_dir.mkdir(exist_ok=True)

    metric_suite = MetricSuite(device=device)
    results = []

    print("\n--- Evaluating Test Scenes ---", flush=True)

    for sid in test_ids:
        h_path = hazy_dir / f"{sid}_hazy.png"
        g_path = gt_dir / f"{sid}_GT.png"
        if not (h_path.exists() and g_path.exists()):
            raise FileNotFoundError(f"Missing pair for scene {sid}")

        h_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(h_path)), (400, 300)), cv2.COLOR_BGR2RGB) / 255.0
        g_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(g_path)), (400, 300)), cv2.COLOR_BGR2RGB) / 255.0

        # 1. DetailEnhance / Paper Method
        bgr_u8 = (np.clip(h_rgb, 0, 1) * 255).astype(np.uint8)
        enh_bgr = cv2.detailEnhance(cv2.cvtColor(bgr_u8, cv2.COLOR_RGB2BGR), sigma_s=10.0, sigma_r=0.15)
        i_enh = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        i_paper = i_enh.copy()

        # 2. DCP
        a_dcp, _, _ = estimate_atmospheric_light_dcp(h_rgb)
        t_est = np.clip(1.0 - 0.90 * h_rgb.min(axis=2) / (a_dcp.max() + 1e-4), 0.12, 0.95)
        t3 = t_est[..., None]
        i_dcp = np.clip((h_rgb - a_dcp.reshape(1, 1, 3) * (1.0 - t3)) / t3, 0.0, 1.0)

        # 3. Proposed DS-GLAN
        t_h = torch.from_numpy(h_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
        t_t = torch.from_numpy(t_est).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            out = ds_model(t_h, t_t)
            a_ds = out["A_pred"][0].permute(1, 2, 0).cpu().numpy()
            i_ds = np.clip((h_rgb - a_ds * (1.0 - t3)) / t3, 0.0, 1.0)

        m_hazy = metric_suite.compute(h_rgb, g_rgb)
        m_paper = metric_suite.compute(i_paper, g_rgb)
        m_dcp = metric_suite.compute(i_dcp, g_rgb)
        m_ds = metric_suite.compute(i_ds, g_rgb)

        results.append({
            "scene_id": sid,
            "Hazy": m_hazy,
            "DetailEnhance / Paper": m_paper,
            "DCP": m_dcp,
            "DS-GLAN (Ours)": m_ds
        })

        # Save comparison image
        vis = np.hstack([
            (h_rgb * 255).astype(np.uint8),
            (i_paper * 255).astype(np.uint8),
            (i_dcp * 255).astype(np.uint8),
            (i_ds * 255).astype(np.uint8),
            (g_rgb * 255).astype(np.uint8)
        ])
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(vis_dir / f"comparison_scene_{sid}.png"), vis_bgr)

        print(f"Scene {sid:>2s} | Paper PSNR: {m_paper['PSNR']:5.2f} dB | DCP: {m_dcp['PSNR']:5.2f} dB | DS-GLAN: {m_ds['PSNR']:5.2f} dB (Gain over Paper: {m_ds['PSNR'] - m_paper['PSNR']:+5.2f} dB)", flush=True)

    save_report(run, "DS-GLAN", results, device=device, torch_version=torch.__version__,
                checkpoint=ckpt_path.name)


if __name__ == "__main__":
    main()

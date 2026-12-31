import time
import cv2
import numpy as np
import torch
import torch.nn as nn

from models.ds_glan import DS_GLAN
from utils.dcp import estimate_atmospheric_light_dcp
from utils.losses import DehazingCompoundLoss
from utils.metrics import MetricSuite

from utils.protocol import ROOT, TEST_IDS, new_run, save_report, SEED, training_ids


def main():
    print("Initializing Fast Dense-Haze Benchmark & Training...", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Compute Device: {device.upper()}", flush=True)

    hazy_dir = ROOT / "data" / "Dense-Haze" / "hazy"
    gt_dir = ROOT / "data" / "Dense-Haze" / "GT"

    paired = [f.name.removesuffix("_hazy.png") for f in hazy_dir.glob("*_hazy.png")
              if (gt_dir / f.name.replace("_hazy.png", "_GT.png")).is_file()]
    train_ids = training_ids(paired)
    test_ids = TEST_IDS
    torch.manual_seed(SEED)
    print(f"Loading {len(train_ids)} training scenes and {len(test_ids)} test scenes...", flush=True)

    train_data = []
    for sid in train_ids:
        h_path = hazy_dir / f"{sid}_hazy.png"
        g_path = gt_dir / f"{sid}_GT.png"
        h_img = cv2.cvtColor(cv2.resize(cv2.imread(str(h_path)), (320, 240)), cv2.COLOR_BGR2RGB) / 255.0
        g_img = cv2.cvtColor(cv2.resize(cv2.imread(str(g_path)), (320, 240)), cv2.COLOR_BGR2RGB) / 255.0
        a_dcp, _, _ = estimate_atmospheric_light_dcp(h_img)
        t_est = np.clip(1.0 - 0.90 * h_img.min(axis=2) / (a_dcp.max() + 1e-4), 0.12, 0.95)
        train_data.append({
            "sid": sid,
            "h": h_img,
            "g": g_img,
            "a": a_dcp,
            "t": t_est
        })

    # Initialize DS-GLAN
    ds_model = DS_GLAN(pretrained=True).to(device)
    criterion = DehazingCompoundLoss(
        lambda_airlight=1.0,
        lambda_recon=3.0,
        lambda_ssim=1.0,
        lambda_perceptual=0.0,  # Fast and strictly stable on CPU/GPU
        lambda_smoothness=0.1,
        lambda_residual=0.05,
        device=device
    )
    optimizer = torch.optim.AdamW(ds_model.parameters(), lr=4.5e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=25, eta_min=2e-5)

    print("\n--- Training DS-GLAN on Dense-Haze ---", flush=True)
    epochs = 25
    t_start = time.perf_counter()

    for ep in range(epochs):
        ds_model.train()
        total_loss, total_air, total_rec = 0.0, 0.0, 0.0
        np.random.seed(SEED + ep)
        indices = np.random.permutation(len(train_data))

        for idx in indices:
            item = train_data[idx]
            t_h = torch.from_numpy(item["h"]).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t_g = torch.from_numpy(item["g"]).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t_t = torch.from_numpy(item["t"]).unsqueeze(0).unsqueeze(0).float().to(device)
            t_a = torch.from_numpy(item["a"]).view(1, 3, 1, 1).repeat(1, 1, 240, 320).float().to(device)

            optimizer.zero_grad()
            out = ds_model(t_h, t_t)
            loss, bdown = criterion(out, t_h, t_g, t_t, t_a)
            loss.backward()
            nn.utils.clip_grad_norm_(ds_model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += bdown["total"]
            total_air += bdown["airlight"]
            total_rec += bdown["recon"]

        scheduler.step()
        n_samples = len(train_data)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"Epoch {ep+1:02d}/{epochs:02d} | Loss: {total_loss/n_samples:.4f} | Air: {total_air/n_samples:.4f} | Recon: {total_rec/n_samples:.4f}", flush=True)

    print(f"Training completed in {time.perf_counter() - t_start:.2f} seconds.", flush=True)

    run = new_run("DS-GLAN")
    torch.save(ds_model.state_dict(), run / "ds_glan_final.pth")
    print(f"Model saved to {run / 'ds_glan_final.pth'}", flush=True)

    # Test Evaluation
    print("\n--- Running Multi-Scene Test Evaluation ---", flush=True)
    metric_suite = MetricSuite(device=device)
    ds_model.eval()

    results = []
    vis_dir = run / "benchmark_visuals"
    vis_dir.mkdir(exist_ok=True)

    for sid in test_ids:
        h_path = hazy_dir / f"{sid}_hazy.png"
        g_path = gt_dir / f"{sid}_GT.png"

        h_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(h_path)), (400, 300)), cv2.COLOR_BGR2RGB) / 255.0
        g_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(g_path)), (400, 300)), cv2.COLOR_BGR2RGB) / 255.0

        # 1. DetailEnhance / Paper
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

        # Save visual comparison: Hazy | Paper/DetailEnhance | DCP | DS-GLAN | Ground Truth
        vis = np.hstack([
            (h_rgb * 255).astype(np.uint8),
            (i_paper * 255).astype(np.uint8),
            (i_dcp * 255).astype(np.uint8),
            (i_ds * 255).astype(np.uint8),
            (g_rgb * 255).astype(np.uint8)
        ])
        vis_bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(vis_dir / f"comparison_scene_{sid}.png"), vis_bgr)

        print(f"Scene {sid:>2s} | Paper PSNR: {m_paper['PSNR']:5.2f} dB | DCP: {m_dcp['PSNR']:5.2f} dB | DS-GLAN: {m_ds['PSNR']:5.2f} dB (Gain: {m_ds['PSNR'] - m_paper['PSNR']:+5.2f} dB)", flush=True)

    save_report(run, "DS-GLAN", results, device=device, torch_version=torch.__version__,
                train_scenes=train_ids, seed=SEED, epochs=epochs)


if __name__ == "__main__":
    main()

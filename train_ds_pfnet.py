import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ds_pfnet import DualPriorPhysicsNet
from utils.dcp import estimate_atmospheric_light_dcp
from utils.losses import ssim_loss_fn
from utils.metrics import MetricSuite

from utils.protocol import ROOT, TEST_IDS, new_run, save_report, SEED, training_ids


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using Compute Device: {device.upper()}", flush=True)

    hazy_dir = ROOT / "data" / "Dense-Haze" / "hazy"
    gt_dir = ROOT / "data" / "Dense-Haze" / "GT"

    paired = [f.name.removesuffix("_hazy.png") for f in hazy_dir.glob("*_hazy.png")
              if (gt_dir / f.name.replace("_hazy.png", "_GT.png")).is_file()]
    train_ids = training_ids(paired)
    test_ids = TEST_IDS
    torch.manual_seed(SEED)
    print(f"Total paired scenes: {len(paired)} (Train: {len(train_ids)}, Test: {len(test_ids)})", flush=True)

    print("Loading training data...", flush=True)
    train_data = []
    for sid in train_ids:
        h_path = hazy_dir / f"{sid}_hazy.png"
        g_path = gt_dir / f"{sid}_GT.png"
        h_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(h_path)), (320, 240)), cv2.COLOR_BGR2RGB) / 255.0
        g_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(g_path)), (320, 240)), cv2.COLOR_BGR2RGB) / 255.0

        a_dcp, _, _ = estimate_atmospheric_light_dcp(h_rgb)
        t_dcp = np.clip(1.0 - 0.90 * h_rgb.min(axis=2) / (a_dcp.max() + 1e-4), 0.12, 0.95)
        depth_proxy = np.clip(1.0 - t_dcp * 0.95, 0.0, 1.0)

        train_data.append({
            "sid": sid,
            "h": h_rgb,
            "g": g_rgb,
            "a_dcp": a_dcp,
            "t_dcp": t_dcp,
            "depth": depth_proxy,
        })

    model = DualPriorPhysicsNet(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    epochs = 25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    print("\n--- Training Confidence-Gated DP-PGFNet on Dense-Haze ---", flush=True)
    t_start = time.perf_counter()

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        np.random.seed(SEED + ep)
        indices = np.random.permutation(len(train_data))

        for idx in indices:
            item = train_data[idx]
            h_arr, g_arr, d_arr, t_arr = item["h"], item["g"], item["depth"], item["t_dcp"]
            if np.random.rand() > 0.5:
                h_arr = np.ascontiguousarray(h_arr[:, ::-1, :])
                g_arr = np.ascontiguousarray(g_arr[:, ::-1, :])
                d_arr = np.ascontiguousarray(d_arr[:, ::-1])
                t_arr = np.ascontiguousarray(t_arr[:, ::-1])

            t_h = torch.from_numpy(h_arr).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t_g = torch.from_numpy(g_arr).permute(2, 0, 1).unsqueeze(0).float().to(device)
            t_d = torch.from_numpy(d_arr).unsqueeze(0).unsqueeze(0).float().to(device)
            t_t = torch.from_numpy(t_arr).unsqueeze(0).unsqueeze(0).float().to(device)
            t_a = torch.from_numpy(item["a_dcp"]).view(1, 3, 1, 1).float().to(device)

            optimizer.zero_grad()
            out = model(t_h, t_d, t_t, t_a)

            loss_mse = F.mse_loss(out["I_final"], t_g)
            loss_l1 = F.l1_loss(out["I_final"], t_g)
            loss_ssim = ssim_loss_fn(out["I_final"], t_g)
            loss_phys = F.l1_loss(out["I_phys"], t_g)
            loss_res = torch.mean(out["delta_i"] ** 2) + torch.mean(out["delta_a"] ** 2)

            total_loss = 1.5 * loss_mse + 0.8 * loss_l1 + 0.5 * loss_ssim + 0.3 * loss_phys + 0.05 * loss_res
            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            ep_loss += total_loss.item()

        scheduler.step()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"Epoch {ep+1:02d}/{epochs:02d} | Loss: {ep_loss/len(train_data):.4f} | LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

    print(f"Training completed in {time.perf_counter() - t_start:.2f} seconds.", flush=True)

    run = new_run("DP-PGFNet")
    torch.save(model.state_dict(), run / "ds_pfnet_final.pth")
    print(f"Saved checkpoint to: {run / 'ds_pfnet_final.pth'}", flush=True)

    print("\n--- Evaluating on 11 Unseen Test Scenes ---", flush=True)
    model.eval()
    metric_suite = MetricSuite(device=device)

    results = []
    vis_dir = run / "benchmark_visuals"
    vis_dir.mkdir(exist_ok=True)

    print(f"{'Scene':<8} | {'Hazy':<8} | {'Paper':<8} | {'DCP':<8} | {'Ours (Final)':<14} | {'Gain vs DCP':<12}")
    print("-" * 75)

    for sid in test_ids:
        h_path = hazy_dir / f"{sid}_hazy.png"
        g_path = gt_dir / f"{sid}_GT.png"
        h_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(h_path)), (400, 300)), cv2.COLOR_BGR2RGB) / 255.0
        g_rgb = cv2.cvtColor(cv2.resize(cv2.imread(str(g_path)), (400, 300)), cv2.COLOR_BGR2RGB) / 255.0

        bgr_u8 = (np.clip(h_rgb, 0, 1) * 255).astype(np.uint8)
        enh_bgr = cv2.detailEnhance(cv2.cvtColor(bgr_u8, cv2.COLOR_RGB2BGR), sigma_s=10.0, sigma_r=0.15)
        i_paper = cv2.cvtColor(enh_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        a_dcp, _, _ = estimate_atmospheric_light_dcp(h_rgb)
        t_dcp = np.clip(1.0 - 0.90 * h_rgb.min(axis=2) / (a_dcp.max() + 1e-4), 0.12, 0.95)
        t3_dcp = t_dcp[..., None]
        i_dcp = np.clip((h_rgb - a_dcp.reshape(1, 1, 3) * (1.0 - t3_dcp)) / t3_dcp, 0.0, 1.0)

        depth_proxy = np.clip(1.0 - t_dcp * 0.95, 0.0, 1.0)
        t_h = torch.from_numpy(h_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device)
        t_d = torch.from_numpy(depth_proxy).unsqueeze(0).unsqueeze(0).float().to(device)
        t_t = torch.from_numpy(t_dcp).unsqueeze(0).unsqueeze(0).float().to(device)
        t_a = torch.from_numpy(a_dcp).view(1, 3, 1, 1).float().to(device)

        with torch.no_grad():
            out = model(t_h, t_d, t_t, t_a)
            i_ours = out["I_final"][0].permute(1, 2, 0).cpu().numpy()

        m_hazy = metric_suite.compute(h_rgb, g_rgb)
        m_paper = metric_suite.compute(i_paper, g_rgb)
        m_dcp = metric_suite.compute(i_dcp, g_rgb)
        m_ours = metric_suite.compute(i_ours, g_rgb)

        results.append({
            "scene_id": sid,
            "Hazy": m_hazy,
            "Paper": m_paper,
            "DCP": m_dcp,
            "Ours": m_ours,
        })

        p_h = m_hazy["PSNR"]
        p_p = m_paper["PSNR"]
        p_d = m_dcp["PSNR"]
        p_o = m_ours["PSNR"]

        vis = np.hstack([
            (h_rgb * 255).astype(np.uint8),
            (i_paper * 255).astype(np.uint8),
            (i_dcp * 255).astype(np.uint8),
            (i_ours * 255).astype(np.uint8),
            (g_rgb * 255).astype(np.uint8),
        ])
        cv2.imwrite(str(vis_dir / f"comparison_scene_{sid}.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

        print(f"Scene {sid:<2s} | {p_h:6.2f}   | {p_p:6.2f}   | {p_d:6.2f}   | {p_o:6.2f} dB        | {p_o - p_d:+5.2f} dB", flush=True)

    print("-" * 75)
    save_report(run, "DP-PGFNet", results, device=device, torch_version=torch.__version__,
                train_scenes=train_ids, seed=SEED, epochs=epochs)


if __name__ == "__main__":
    main()

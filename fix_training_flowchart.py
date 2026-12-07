import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
import shutil

base_dir = Path(r"C:\Users\ASUS\.gemini\antigravity\scratch\Dehazing_DS_GLAN_Research_Project")
fig_dir = base_dir / "ieee_overleaf_package" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

def draw_box(ax, x, y, w, h, text, subtext="", color="#E2E8F0", border="#475569", text_color="#0F2043", fontsize=9):
    rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                                  facecolor=color, edgecolor=border, linewidth=1.5)
    ax.add_patch(rect)
    if subtext:
        ax.text(x + w/2, y + h/2 + 0.14, text, fontsize=fontsize, fontweight="bold", ha="center", va="center", color=text_color)
        ax.text(x + w/2, y + h/2 - 0.18, subtext, fontsize=fontsize-1.8, ha="center", va="center", color="#334155")
    else:
        ax.text(x + w/2, y + h/2, text, fontsize=fontsize, fontweight="bold", ha="center", va="center", color=text_color)

def draw_arrow(ax, x1, y1, x2, y2, color="#1E293B"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="->", color=color, lw=1.5, mutation_scale=12))

fig, ax = plt.subplots(figsize=(11, 5.4), dpi=300)
ax.set_xlim(0, 11)
ax.set_ylim(0, 5.5)
ax.axis("off")

ax.text(5.5, 5.25, "Physics-Guided Compound Optimization Workflow",
        fontsize=12.5, fontweight="bold", ha="center", va="center", color="#0F2043")

draw_box(ax, 0.4, 2.7, 1.9, 1.15, "Network Prediction", "T, A, γ(x), ΔI(x)", color="#EFF6FF", border="#1E3A8A")
draw_box(ax, 0.4, 0.9, 1.9, 1.15, "Physical Inversion", "I_phys & I_final (Eq. 6-7)", color="#FEF2F2", border="#B91C1C")
draw_arrow(ax, 1.35, 2.7, 1.35, 2.05)

# Loss Boxes
draw_box(ax, 3.0, 3.55, 2.5, 0.78, "1. L_MSE (Pixel Fidelity)", "||I_final - I_GT||₂²", color="#F1F5F9", border="#475569")
draw_box(ax, 3.0, 2.48, 2.5, 0.78, "2. L_L1 (Global + Phys)", "||I_final - I_GT||₁ + ||I_phys - I_GT||₁", color="#F1F5F9", border="#475569")
draw_box(ax, 3.0, 1.41, 2.5, 0.78, "3. L_SSIM (Structural)", "1 - SSIM(I_final, I_GT)", color="#F1F5F9", border="#475569")
draw_box(ax, 3.0, 0.34, 2.5, 0.78, "4. L_reg (Regularizer)", "||ΔI||₂² + ||ΔA||₂²", color="#F1F5F9", border="#475569")

draw_arrow(ax, 2.3, 3.4, 3.0, 3.9)
draw_arrow(ax, 2.3, 1.6, 3.0, 2.85)
draw_arrow(ax, 2.3, 1.35, 3.0, 1.78)
draw_arrow(ax, 2.3, 2.95, 3.0, 0.75)

# Weighted Aggregator
draw_box(ax, 6.2, 1.85, 2.1, 1.25, "Compound Loss\nAggregator", "L = Σ λ_i · L_i", color="#FEF3C7", border="#D97706")
for y_pos in [3.94, 2.87, 1.80, 0.73]:
    ax.plot([5.5, 5.85, 5.85, 6.2], [y_pos, y_pos, 2.47, 2.47], color="#D97706", lw=1.3)

# Optimizer Box
draw_box(ax, 8.8, 1.85, 1.9, 1.25, "AdamW Optimizer", "Cosine Annealing\nBackpropagation", color="#DCFCE7", border="#16A34A")
draw_arrow(ax, 8.3, 2.47, 8.8, 2.47)

# Clean Backprop loop arrow well ABOVE all boxes (y=4.68)
ax.plot([9.75, 9.75, 1.35, 1.35], [3.10, 4.68, 4.68, 3.92], color="#16A34A", lw=1.6, linestyle="--")
draw_arrow(ax, 1.35, 4.10, 1.35, 3.88, color="#16A34A")
ax.text(5.55, 4.86, "Backpropagation: Gradients update Dual-Prior Encoders, Gated Fusion, and Physics Heads",
        fontsize=8.2, color="#15803D", fontweight="bold", ha="center", va="center")

plt.tight_layout()
out_path = fig_dir / "training_loss_flowchart.png"
plt.savefig(out_path, bbox_inches="tight", dpi=300)
plt.close()

# Sync to springer_sivp_overleaf_package/figures as well
shutil.copy2(out_path, base_dir / "springer_sivp_overleaf_package" / "figures" / "training_loss_flowchart.png")
print("Updated clean training_loss_flowchart.png without overlap.")

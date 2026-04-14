"""
Generate a canonical index diagram for LIBERO-Aliased grid positions.

This produces a labeled image showing the exact (x, y) coordinate and z-index
assignment for each N value. The recording protocol MUST match these.
"""
import sys, os
sys.path.insert(0, '/tmp/libero_repo')
os.environ['MUJOCO_GL'] = 'egl'
sys.path.insert(0, '.')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

from benchmark_design.build_aliased_bddl import grid_positions
from libero.libero.envs import OffScreenRenderEnv


def render_one_scene(bddl_path):
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=512,
        camera_widths=512,
    )
    env.seed(42)
    obs = env.reset()
    img = obs["agentview_image"]
    env.close()
    return img


def world_to_image_approx(x_world, y_world):
    """
    Map world coordinates to approximate image pixel coordinates.
    LIBERO's agentview is at (y positive → right, x positive → down-toward-robot).
    This is an approximation for labeling purposes only.
    Camera image is 512x512.
    """
    # From empirical checks on the rendered images:
    # - x in [-0.3, 0.3] maps vertically (roughly rows 100..400)
    # - y in [-0.3, 0.3] maps horizontally (roughly cols 100..400)
    # (x is front-back axis of table, y is left-right)
    cx = 256 - int(y_world * 600)  # y → column (flipped)
    cy = 256 - int(x_world * 600)  # x → row (depth)
    return cx, cy


def make_diagram(N, out_path):
    bddl_path = Path(f"./benchmark_design/bddl_aliased/spatial_aliased_N{N}_z1.bddl")
    if not bddl_path.exists():
        print(f"  Missing BDDL for N={N}")
        return

    img = render_one_scene(bddl_path)
    positions = grid_positions(N)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    # Left: image with overlaid index labels
    axes[0].imshow(img)
    axes[0].set_title(f"N={N}: canonical z-index on rendered scene", fontsize=12)
    for i, (x, y) in enumerate(positions, start=1):
        cx, cy = world_to_image_approx(x, y)
        axes[0].annotate(
            f"z={i}",
            xy=(cx, cy),
            xytext=(cx + 25, cy - 25),
            fontsize=14,
            fontweight="bold",
            color="yellow",
            arrowprops=dict(arrowstyle="->", color="yellow", lw=2),
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7),
        )
    axes[0].axis("off")

    # Right: schematic top-down view with coordinates
    ax = axes[1]
    ax.set_xlim(-0.35, 0.35)
    ax.set_ylim(-0.35, 0.35)
    ax.set_aspect("equal")
    ax.set_title(f"N={N}: top-down schematic (x=depth, y=left-right)", fontsize=12)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    # Draw robot indicator at x=+0.35 (front of table, where robot is)
    ax.annotate("ROBOT", xy=(0.3, 0), ha="center", fontsize=10,
                bbox=dict(boxstyle="round", facecolor="lightblue"))
    # Draw table outline
    ax.add_patch(plt.Rectangle((-0.3, -0.3), 0.6, 0.6, fill=False, edgecolor="black"))
    # Draw plate (front)
    ax.plot(0.20, 0.0, "o", markersize=30, color="tan", mec="brown")
    ax.annotate("plate", xy=(0.20, 0.0), ha="center", va="center", fontsize=8)
    # Draw bowls with z labels
    for i, (x, y) in enumerate(positions, start=1):
        ax.plot(x, y, "o", markersize=25, color="black")
        ax.annotate(f"z={i}", xy=(x, y), ha="center", va="center",
                   color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("x (depth, + is toward robot)")
    ax.set_ylabel("y (left ← 0 → right)")
    ax.grid(alpha=0.3)

    fig.suptitle(
        f"LIBERO-Aliased N={N}: Canonical z-index ↔ Position Mapping\n"
        f"Use this mapping when recording human videos.",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out_path}")


def main():
    out_dir = Path("./benchmark_design/index_diagrams")
    out_dir.mkdir(parents=True, exist_ok=True)
    for N in [2, 4, 8]:
        make_diagram(N, out_dir / f"index_diagram_N{N}.png")


if __name__ == "__main__":
    main()

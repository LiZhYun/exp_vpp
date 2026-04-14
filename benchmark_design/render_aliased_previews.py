"""
Render preview images of aliased LIBERO scenes.
Outputs: benchmark_design/scene_previews/*.png
"""
import os, sys
sys.path.insert(0, '/tmp/libero_repo')
os.environ['MUJOCO_GL'] = 'egl'

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from libero.libero.envs import OffScreenRenderEnv


def render_scene(bddl_path, seed=42):
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=384,
        camera_widths=384,
    )
    env.seed(seed)
    obs = env.reset()
    img_agent = obs["agentview_image"]
    img_grip = obs.get("robot0_eye_in_hand_image", obs.get("eye_in_hand_rgb"))
    env.close()
    return img_agent, img_grip


def main():
    bddl_dir = Path("./benchmark_design/bddl_aliased")
    out_dir = Path("./benchmark_design/scene_previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Representative scenes
    examples = [
        ("N=1, z=1",  "spatial_aliased_N1_z1.bddl"),
        ("N=2, z=1",  "spatial_aliased_N2_z1.bddl"),
        ("N=2, z=2",  "spatial_aliased_N2_z2.bddl"),
        ("N=4, z=1",  "spatial_aliased_N4_z1.bddl"),
        ("N=4, z=3",  "spatial_aliased_N4_z3.bddl"),
        ("N=8, z=1",  "spatial_aliased_N8_z1.bddl"),
        ("N=8, z=5",  "spatial_aliased_N8_z5.bddl"),
    ]

    n = len(examples)
    fig, axes = plt.subplots(2, n, figsize=(4 * n, 8))

    for i, (label, fname) in enumerate(examples):
        bddl_path = bddl_dir / fname
        if not bddl_path.exists():
            print(f"  Skip (missing): {bddl_path}")
            continue
        try:
            img_agent, img_grip = render_scene(bddl_path)
            axes[0, i].imshow(img_agent)
            axes[0, i].set_title(f"{label}\nagentview", fontsize=10)
            axes[0, i].axis("off")
            if img_grip is not None:
                axes[1, i].imshow(img_grip)
                axes[1, i].set_title(f"{label}\neye-in-hand", fontsize=10)
            axes[1, i].axis("off")
            print(f"  Rendered: {label}")

            # Also save individual high-res images
            indiv_path = out_dir / f"{bddl_path.stem}.png"
            plt.imsave(str(indiv_path), img_agent)
        except Exception as e:
            print(f"  FAIL {fname}: {e}")
            axes[0, i].text(0.5, 0.5, "FAIL", ha="center", va="center",
                           transform=axes[0, i].transAxes, fontsize=20, color="red")
            axes[0, i].axis("off")
            axes[1, i].axis("off")

    fig.suptitle("LIBERO-Aliased Benchmark: N identical bowls per scene",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    grid_path = out_dir / "overview_grid.png"
    plt.savefig(grid_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"\nSaved grid: {grid_path}")


if __name__ == "__main__":
    main()

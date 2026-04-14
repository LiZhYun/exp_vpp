"""
Preview aliased LIBERO scenes by rendering them.

Loads each BDDL file, sets up a LIBERO OffScreenRenderEnv, resets the scene,
and saves a top-down (agentview) screenshot.
"""

import os
import sys
sys.path.insert(0, '/tmp/libero_repo')
os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from libero.libero.envs import OffScreenRenderEnv


def render_one(bddl_path, out_path):
    """Render a single BDDL scene and save a preview image."""
    try:
        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=384,
            camera_widths=384,
        )
        env.seed(42)
        obs = env.reset()

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))

        # Agentview (third-person)
        axes[0].imshow(obs["agentview_image"])
        axes[0].set_title("Agent View (third-person)", fontsize=10)
        axes[0].axis("off")

        # Eye-in-hand
        if "robot0_eye_in_hand_image" in obs:
            axes[1].imshow(obs["robot0_eye_in_hand_image"])
        elif "eye_in_hand_rgb" in obs:
            axes[1].imshow(obs["eye_in_hand_rgb"])
        axes[1].set_title("Eye in Hand (gripper camera)", fontsize=10)
        axes[1].axis("off")

        task_name = bddl_path.stem
        fig.suptitle(f"LIBERO-Aliased: {task_name}", fontsize=12, fontweight='bold')
        plt.tight_layout()
        plt.savefig(out_path, dpi=100, bbox_inches='tight')
        plt.close()
        env.close()
        return True
    except Exception as e:
        print(f"  ERROR rendering {bddl_path}: {e}")
        return False


def main():
    bddl_dir = Path("./benchmark_design/bddl_aliased")
    out_dir = Path("./benchmark_design/scene_previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pick one representative per N to visualize
    examples = [
        "spatial_aliased_N1_z1.bddl",
        "spatial_aliased_N2_z1.bddl",
        "spatial_aliased_N2_z2.bddl",
        "spatial_aliased_N4_z1.bddl",
        "spatial_aliased_N4_z3.bddl",
        "spatial_aliased_N8_z1.bddl",
        "spatial_aliased_N8_z5.bddl",
    ]

    success = 0
    for fname in examples:
        bddl_path = bddl_dir / fname
        if not bddl_path.exists():
            print(f"  Skip (missing): {bddl_path}")
            continue

        out_path = out_dir / f"{bddl_path.stem}.png"
        print(f"  Rendering: {fname}")
        if render_one(bddl_path, out_path):
            print(f"    Saved: {out_path}")
            success += 1

    print(f"\nRendered {success}/{len(examples)} previews to {out_dir}/")


if __name__ == "__main__":
    main()

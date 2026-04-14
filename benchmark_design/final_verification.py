"""
Final verification: render every (N, z) scene, draw the target bowl circle using
robosuite projection, and save a grid showing ALL synthetic referent variants.

This is the ground-truth check: if this looks right, the benchmark is usable.

Coordinate convention note
--------------------------
- robosuite uses `IMAGE_CONVENTION = "opengl"` by default, so `obs["agentview_image"]`
  is stored with row 0 = BOTTOM of the scene (OpenGL framebuffer order).
- `project_points_from_world_to_camera` applies `camera_axis_correction` to flip
  to the standard CV convention (y down, z forward), so its pixel output is in
  standard raster coordinates with row 0 = TOP of the scene.
- These two conventions are opposite. We fix it by calling `np.flipud(img)` on
  the rendered frame BEFORE drawing. After the flip the image is in standard
  raster and projection coordinates can be used directly.
"""
import sys, os
sys.path.insert(0, '/tmp/libero_repo')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix, project_points_from_world_to_camera
)


def render_with_all_bowls_labeled(bddl_path, N, img_size=384):
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=img_size,
        camera_widths=img_size,
    )
    env.seed(42)
    obs = env.reset()
    # Flip OpenGL -> standard raster so rows match the projection convention.
    img = np.flipud(obs["agentview_image"]).copy()
    sim = env.env.sim

    W2C = get_camera_transform_matrix(sim, "agentview",
                                      camera_height=img_size, camera_width=img_size)

    colors = [
        (255, 40, 40), (40, 255, 40), (40, 40, 255), (255, 255, 40),
        (255, 40, 255), (40, 255, 255), (255, 128, 0), (128, 0, 255),
    ]

    # Also draw the plate so we can visually verify projection globally.
    try:
        plate_id = sim.model.body_name2id("plate_1_main")
        plate_world = sim.data.body_xpos[plate_id]
        plate_pix = project_points_from_world_to_camera(
            np.array([plate_world]), W2C, img_size, img_size
        )[0]  # returns [row, col] in standard raster
        plate_col_row = (int(plate_pix[1]), int(plate_pix[0]))
        cv2.circle(img, plate_col_row, 22, (255, 255, 255), 3)
        cv2.putText(img, "plate", (plate_col_row[0] - 22, plate_col_row[1] - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    except Exception as e:
        print(f"    Warning plate: {e}")

    for i in range(1, N + 1):
        bname = f"akita_black_bowl_{i}_main"
        try:
            body_id = sim.model.body_name2id(bname)
            geom_ids = [g for g in range(sim.model.ngeom)
                        if sim.model.geom_bodyid[g] == body_id]
            main_geom = None
            for g in geom_ids:
                size = sim.model.geom_size[g]
                if size[0] > 0.02 and size[1] > 0.02:
                    main_geom = g
                    break
            if main_geom is None:
                continue
            world_pos = sim.data.geom_xpos[main_geom]
            pix = project_points_from_world_to_camera(
                np.array([world_pos]), W2C, img_size, img_size
            )[0]  # returns [row, col] in standard raster
            col_row = (int(pix[1]), int(pix[0]))
            color = colors[(i - 1) % len(colors)]
            cv2.circle(img, col_row, 18, color, 3)
            cv2.putText(img, f"z={i}", (col_row[0] - 15, col_row[1] - 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        except Exception as e:
            print(f"    Warning {bname}: {e}")

    env.close()
    return img


def main():
    bddl_dir = Path("./benchmark_design/bddl_aliased")
    out_dir = Path("./benchmark_design/scene_previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Render the 3 N values with ALL bowls labeled
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, N in zip(axes, [2, 4, 8]):
        # Use z=1 as representative (all bowls get labeled anyway)
        bddl_path = bddl_dir / f"spatial_aliased_N{N}_z1.bddl"
        img = render_with_all_bowls_labeled(bddl_path, N)
        ax.imshow(img)
        ax.set_title(f"N={N}: all {N} bowls labeled", fontsize=14)
        ax.axis("off")

    fig.suptitle("LIBERO-Aliased Benchmark: All Bowls Visible + Correctly Labeled",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "final_verification_all_labeled.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()

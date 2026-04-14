"""
Verify the projection: for each N, render the scene and draw a numbered circle
on EVERY bowl (not just the target). This makes it immediately visible whether
the world->pixel mapping is correct.

Uses robosuite's validated `project_points_from_world_to_camera` utility, and
reconciles it with the raw `agentview_image` by flipping the image to standard
raster convention (row 0 = top of scene). See `final_verification.py` for the
full OpenGL/OpenCV coordinate-convention derivation.
"""
import os, sys
sys.path.insert(0, '/tmp/libero_repo')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['MUJOCO_GL'] = 'egl'

import numpy as np
import cv2
from pathlib import Path
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils.camera_utils import (
    get_camera_transform_matrix, project_points_from_world_to_camera
)


def project_one(sim, W2C, world_pos, img_size):
    pix = project_points_from_world_to_camera(
        np.array([world_pos]), W2C, img_size, img_size
    )[0]  # returns [row, col] in standard raster
    return (int(pix[1]), int(pix[0]))  # cv2 (x, y) = (col, row)


def annotate_scene(bddl_path, img_size=384):
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=img_size,
        camera_widths=img_size,
    )
    env.seed(42)
    obs = env.reset()

    # Flip OpenGL -> standard raster so pixel drawing matches the scene.
    img = np.flipud(obs["agentview_image"]).copy()
    sim = env.env.sim

    W2C = get_camera_transform_matrix(sim, "agentview",
                                      camera_height=img_size, camera_width=img_size)

    # Collect all bowls (indexed) using their main visible geom for accuracy.
    bowl_info = []
    for name in sim.model.body_names:
        if name.startswith("akita_black_bowl_") and name.endswith("_main"):
            body_id = sim.model.body_name2id(name)
            parts = name.split("_")
            idx = int(parts[-2])

            geom_ids = [g for g in range(sim.model.ngeom)
                        if sim.model.geom_bodyid[g] == body_id]
            main_geom = None
            for g in geom_ids:
                size = sim.model.geom_size[g]
                if size[0] > 0.02 and size[1] > 0.02:
                    main_geom = g
                    break
            world_pos = (sim.data.geom_xpos[main_geom].copy()
                         if main_geom is not None
                         else sim.data.body_xpos[body_id].copy())
            pixel = project_one(sim, W2C, world_pos, img_size)
            bowl_info.append((idx, world_pos, pixel))

    bowl_info.sort()

    # Plate: use body_xpos (plate is a thin disk, body COM is fine).
    plate_body_id = sim.model.body_name2id("plate_1_main")
    plate_world = sim.data.body_xpos[plate_body_id]
    plate_pixel = project_one(sim, W2C, plate_world, img_size)

    env.close()

    colors = [
        (255, 50, 50), (50, 255, 50), (50, 50, 255),
        (255, 255, 50), (255, 50, 255), (50, 255, 255),
        (255, 128, 0), (128, 0, 255),
    ]
    for i, (idx, _wpos, pixel) in enumerate(bowl_info):
        color = colors[i % len(colors)]
        cv2.circle(img, pixel, 22, color, 3)
        cv2.putText(img, f"z={idx}", (pixel[0] - 15, pixel[1] - 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.circle(img, plate_pixel, 28, (255, 255, 255), 3)
    cv2.putText(img, "plate", (plate_pixel[0] - 22, plate_pixel[1] - 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    return img, bowl_info, plate_pixel


def main():
    bddl_dir = Path("./benchmark_design/bddl_aliased")
    out_dir = Path("./benchmark_design/scene_previews")
    out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    Ns = [2, 4, 8]
    fig, axes = plt.subplots(1, len(Ns), figsize=(6 * len(Ns), 6))

    for col, N in enumerate(Ns):
        bddl_path = bddl_dir / f"spatial_aliased_N{N}_z1.bddl"
        if not bddl_path.exists():
            continue
        img, bowl_info, plate_pixel = annotate_scene(bddl_path)

        axes[col].imshow(img)
        axes[col].set_title(f"N={N} (standard raster, labels from projection)",
                            fontsize=11)
        axes[col].axis("off")

        print(f"\nN={N}:")
        for idx, wpos, pixel in bowl_info:
            print(f"  z={idx}: world=({wpos[0]:+.3f}, {wpos[1]:+.3f}, {wpos[2]:+.3f})"
                  f"  pixel={pixel}")
        print(f"  plate: pixel={plate_pixel}")

    fig.suptitle(
        "Projection Verification: each bowl labeled using robosuite projection "
        "+ np.flipud(image)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    out_path = out_dir / "projection_verification.png"
    plt.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

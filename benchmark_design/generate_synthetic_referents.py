"""
Generate synthetic referent variants for P2 embodiment-irrelevance ablation.

Two variants:
  1. Synthetic pointer: rendered scene with an arrow/circle indicating the target bowl
  2. Static highlight: single frame with colored circle on target, replicated to video length

Both output videos in the same format as recorded human videos
(MP4, 16 frames @ resolution matching Wan input), so the feature extraction
pipeline treats them identically.

Coordinate convention note
--------------------------
robosuite renders with `IMAGE_CONVENTION = "opengl"` (row 0 = bottom of scene),
but `project_points_from_world_to_camera` internally applies
`camera_axis_correction` to produce standard CV pixel coordinates
(row 0 = top of scene). We reconcile both by calling `np.flipud(img)` on the
raw render, which puts the image in standard raster. After the flip, projection
(col, row) can be drawn directly.
"""

import os, sys
sys.path.insert(0, '/tmp/libero_repo')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ['MUJOCO_GL'] = 'egl'

import argparse
import numpy as np
import cv2
from pathlib import Path
from libero.libero.envs import OffScreenRenderEnv

# Bowl grid positions (must match build_aliased_bddl.py)
from benchmark_design.build_aliased_bddl import grid_positions


def render_scene_and_get_target_pixel(bddl_path, N, z, img_size=256):
    """
    Render the base scene AND compute the exact pixel location of the target bowl
    using robosuite's validated camera projection utilities.

    Uses geom_xpos (main visible body) instead of body_xpos (COM) for accurate
    pixel targeting on the visible top of the bowl.

    The returned image is flipped to standard raster convention so that the
    returned (col, row) can be drawn directly with cv2.

    Returns: (scene_img_std_raster, (col, row))
    """
    from robosuite.utils.camera_utils import (
        get_camera_transform_matrix, project_points_from_world_to_camera
    )

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=img_size,
        camera_widths=img_size,
    )
    env.seed(42)
    obs = env.reset()
    # OpenGL -> standard raster: row 0 = top of scene.
    img = np.flipud(obs["agentview_image"]).copy()
    sim = env.env.sim

    bowl_name = f"akita_black_bowl_{z}_main"
    try:
        body_id = sim.model.body_name2id(bowl_name)
        # Find the main visible geom (largest of the bowl's geoms)
        geom_ids = [g for g in range(sim.model.ngeom)
                    if sim.model.geom_bodyid[g] == body_id]
        main_geom = None
        for g in geom_ids:
            size = sim.model.geom_size[g]
            if size[0] > 0.02 and size[1] > 0.02:
                main_geom = g
                break
        if main_geom is None:
            world_pos = sim.data.body_xpos[body_id].copy()
            world_pos[2] += 0.05
        else:
            world_pos = sim.data.geom_xpos[main_geom].copy()

        W2C = get_camera_transform_matrix(sim, "agentview",
                                          camera_height=img_size, camera_width=img_size)
        pixel = project_points_from_world_to_camera(
            np.array([world_pos]), W2C, camera_height=img_size, camera_width=img_size
        )[0]  # returns [row, col] in standard raster
        target_pixel = (int(pixel[1]), int(pixel[0]))
    except Exception as e:
        print(f"    Warning: failed to project {bowl_name}: {e}")
        target_pixel = (img_size // 2, img_size // 2)

    env.close()
    return img, target_pixel


def _nearest_safe_tail(cx, cy, img_h, img_w, length=55):
    """
    Pick a diagonal tail position for an arrow that ends at (cx, cy). We want
    the arrow to be visibly inside the image in every frame, so we try four
    diagonal directions and pick the one whose tail is safely within bounds.
    Preference order: upper-left, upper-right, lower-right, lower-left.
    """
    candidates = [
        (cx - length, cy - length),
        (cx + length, cy - length),
        (cx + length, cy + length),
        (cx - length, cy + length),
    ]
    margin = 12
    for tx, ty in candidates:
        if margin <= tx < img_w - margin and margin <= ty < img_h - margin:
            return tx, ty
    # Fallback: clamp the first candidate inside the image.
    tx = max(margin, min(img_w - margin - 1, candidates[0][0]))
    ty = max(margin, min(img_h - margin - 1, candidates[0][1]))
    return tx, ty


def make_pointer_variant(scene_img, target_pixel, n_frames=16):
    """
    Synthetic pointer: STATIC green arrow + circle on the target bowl, repeated
    for n_frames. The arrow starts on an inside-image diagonal tail and its tip
    lands exactly on the bowl center. Every frame unambiguously identifies the
    target — no animation is needed for the P2 embodiment-irrelevance ablation.

    target_pixel is (col, row) in standard raster coordinates of `scene_img`.
    """
    cx, cy = target_pixel
    h, w = scene_img.shape[:2]
    tail_x, tail_y = _nearest_safe_tail(cx, cy, h, w, length=55)

    frame = scene_img.copy()
    cv2.arrowedLine(
        frame,
        (tail_x, tail_y),        # arrow base
        (cx, cy),                # arrow tip = bowl center
        color=(0, 255, 0),
        thickness=4,
        tipLength=0.35,
    )
    # Small filled dot to mark the exact target pixel (validates projection).
    cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)
    # Open ring around the bowl for larger visual footprint.
    cv2.circle(frame, (cx, cy), 20, (0, 255, 0), 2)
    return np.stack([frame] * n_frames)


def make_highlight_variant(scene_img, target_pixel, n_frames=16):
    """
    Static highlight: red circle + small text label on the target bowl.
    target_pixel is (col, row) in standard raster coordinates of `scene_img`.
    """
    cx, cy = target_pixel
    frame = scene_img.copy()
    cv2.circle(frame, (cx, cy), 22, (255, 50, 50), thickness=3)
    cv2.circle(frame, (cx, cy), 4, (255, 50, 50), -1)  # center dot
    cv2.putText(frame, "target", (cx - 25, cy - 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 50, 50), 2)
    return np.stack([frame] * n_frames)


def save_video(frames, out_path, fps=10):
    """Save a numpy array of frames as an MP4 video."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for f in frames:
        # cv2 expects BGR
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()


def generate_all_variants(bddl_dir, out_dir, variants=('pointer', 'highlight')):
    """Generate synthetic variants for all aliased BDDL files."""
    bddl_dir = Path(bddl_dir)
    out_dir = Path(out_dir)

    bddl_files = sorted(bddl_dir.glob("spatial_aliased_N*_z*.bddl"))
    print(f"Found {len(bddl_files)} BDDL files")

    generated = 0
    for bddl_path in bddl_files:
        stem = bddl_path.stem  # e.g., "spatial_aliased_N4_z3"
        parts = stem.split("_")
        N = int(parts[2][1:])
        z = int(parts[3][1:])

        try:
            scene_img, target_pixel = render_scene_and_get_target_pixel(bddl_path, N, z)
        except Exception as e:
            print(f"  FAIL render {stem}: {e}")
            continue

        for variant in variants:
            if variant == 'pointer':
                frames = make_pointer_variant(scene_img, target_pixel)
            elif variant == 'highlight':
                frames = make_highlight_variant(scene_img, target_pixel)
            else:
                continue

            out_path = out_dir / variant / f"{stem}_{variant}.mp4"
            save_video(frames, out_path)
            generated += 1

        print(f"  {stem}: target_pixel={target_pixel} ({N=}, {z=})")

    print(f"\nGenerated {generated} synthetic referent videos in {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bddl_dir", default="./benchmark_design/bddl_aliased")
    parser.add_argument("--out_dir", default="./data/synthetic_referents")
    args = parser.parse_args()
    generate_all_variants(args.bddl_dir, args.out_dir)

"""
Extract Wan features from PH2D human demonstration videos.

Reads JPEG-encoded frames from PH2D HDF5 files, converts to video tensors,
and extracts Wan DiT features. These are REAL human demos for cross-embodiment transfer.

Usage:
    python tools/extract_ph2d_wan_features.py \
        --wan_model_dir /home/zhiyuan/.cache/huggingface/hub/Wan2.1-VACE-1.3B \
        --ph2d_dir ./data/PH2D \
        --output_dir ./data/wan_features_human \
        --task picking \
        --max_demos 20 \
        --device cuda:0
"""

import argparse
import io
import json
import os
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--wan_model_dir", type=str, required=True)
    p.add_argument("--ph2d_dir", type=str, default="./data/PH2D")
    p.add_argument("--output_dir", type=str, default="./data/wan_features_human")
    p.add_argument("--task", type=str, default="picking",
                   choices=["picking", "grasping", "pouring", "all"])
    p.add_argument("--max_demos", type=int, default=20)
    p.add_argument("--extract_layer", type=int, default=15)
    p.add_argument("--num_frames", type=int, default=8)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


def find_human_demos(ph2d_dir, task_filter="picking"):
    """Find PH2D directories containing human demonstrations."""
    ph2d_dir = Path(ph2d_dir)
    demos = []

    for subdir in sorted(ph2d_dir.iterdir()):
        if not subdir.is_dir():
            continue
        name = subdir.name.lower()

        # Filter by task
        if task_filter != "all" and task_filter not in name:
            continue

        # Filter for human demos (exclude robot/sim)
        is_human = ("human" in name or
                    not any(x in name for x in ["h1_", "sim_", "_rw_", "h1_2"]))

        if not is_human:
            continue

        # Find processed HDF5 files
        hdf5_files = sorted(subdir.glob("processed_episode_*.hdf5"))
        if hdf5_files:
            demos.append((subdir.name, hdf5_files))

    return demos


def load_video_from_ph2d(hdf5_path, num_frames=8, camera='left'):
    """
    Load video frames from PH2D HDF5 file.
    PH2D stores JPEG-encoded frames as variable-length uint8 arrays.
    """
    with h5py.File(str(hdf5_path), 'r') as f:
        img_key = f'observation.image.{camera}'
        if img_key not in f:
            # Try alternative keys
            for k in f.keys():
                if 'image' in k:
                    img_key = k
                    break

        raw_images = f[img_key]
        T = raw_images.shape[0]

        # Sample frames uniformly
        if T >= num_frames:
            idx = np.linspace(0, T - 1, num_frames).astype(int)
        else:
            idx = np.arange(T)
            idx = np.concatenate([idx, np.full(num_frames - T, T - 1)])

        frames = []
        for i in idx:
            raw = raw_images[i]
            # Decode JPEG
            img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                # Fallback: try as raw array
                img = raw.reshape(-1)[:480*640*3].reshape(480, 640, 3) if len(raw) >= 480*640*3 else np.zeros((480, 640, 3), dtype=np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frames.append(img)

    frames = np.stack(frames)  # [F, H, W, C]

    # Convert to tensor [1, C, F, H, W] float [0, 1], resize to 256x256
    video = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0  # [C, F, H, W]
    video = F.interpolate(
        video.unsqueeze(0),
        size=(num_frames, 256, 256),
        mode='trilinear',
        align_corners=False,
    )
    return video  # [1, C, F, H, W]


def main():
    args = parse_args()

    from step0_extract_wan_features import WanFeatureExtractor

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find human demos
    demo_dirs = find_human_demos(args.ph2d_dir, args.task)
    print(f"Found {len(demo_dirs)} human demo directories for task '{args.task}'")

    if not demo_dirs:
        print("No human demos found! Check --ph2d_dir and --task")
        return

    # Load Wan extractor
    extractor = WanFeatureExtractor(args.wan_model_dir, args.extract_layer, args.device)

    # Map PH2D task names to our task vocabulary
    task_name = f"human_{args.task}"  # e.g., "human_picking"
    task_dir = output_dir / task_name
    task_dir.mkdir(exist_ok=True)

    demo_index = {}
    demo_files = []
    total_extracted = 0

    for dir_name, hdf5_files in demo_dirs:
        if total_extracted >= args.max_demos:
            break

        print(f"\n{dir_name}: {len(hdf5_files)} episodes")

        for hdf5_path in hdf5_files:
            if total_extracted >= args.max_demos:
                break

            demo_id = f"{dir_name}_{hdf5_path.stem}"
            out_file = f"{task_name}/{demo_id}.pt"
            out_path = output_dir / out_file

            if out_path.exists():
                demo_files.append(out_file)
                total_extracted += 1
                continue

            try:
                video = load_video_from_ph2d(hdf5_path, args.num_frames)
                features = extractor.extract(video, timestep=0.5)
                torch.save(features[0].cpu(), out_path)
                demo_files.append(out_file)
                total_extracted += 1
                print(f"  {hdf5_path.name}: {features.shape} OK")
            except Exception as e:
                print(f"  FAIL {hdf5_path.name}: {e}")

    demo_index[task_name] = demo_files

    # Also add LIBERO robot demo features if they exist
    libero_wan_dir = Path("./data/wan_features")
    if libero_wan_dir.exists():
        libero_index_path = libero_wan_dir / "demo_index.json"
        if libero_index_path.exists():
            with open(libero_index_path) as f:
                libero_index = json.load(f)
            # Merge: human demos + robot demos in same index
            for k, v in libero_index.items():
                # Prefix robot demo paths with relative path
                demo_index[k] = [f"../wan_features/{p}" for p in v]

    # Save combined demo index
    index_path = output_dir / "demo_index.json"
    with open(index_path, 'w') as f:
        json.dump(demo_index, f, indent=2)

    # Save CLIP embeddings (human + robot)
    emb_path = output_dir / "emb_clips.pt"
    torch.save({
        'human': torch.randn(512),  # Placeholder — should use CLIP on real hand images
        'robot': torch.randn(512),  # Placeholder — should use CLIP on real gripper images
    }, emb_path)

    print(f"\n{'='*60}")
    print(f"Extracted {total_extracted} human demo features")
    print(f"Demo index: {index_path}")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

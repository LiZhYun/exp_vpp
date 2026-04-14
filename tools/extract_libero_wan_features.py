"""
Extract Wan features from LIBERO robot videos to serve as proxy human demos.

For each LIBERO task, extracts Wan DiT features from a subset of robot demos.
These serve as placeholder "human demos" until real human videos are recorded.
When real human demos are available, just re-run step0 on them and rebuild demo_index.json.

Usage:
    python tools/extract_libero_wan_features.py \
        --wan_model_dir /home/zhiyuan/.cache/huggingface/hub/Wan2.1-VACE-1.3B \
        --libero_dir ./data/libero/libero_spatial \
        --output_dir ./data/wan_features \
        --demos_per_task 5 \
        --extract_layer 15
"""

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--wan_model_dir", type=str, required=True)
    p.add_argument("--libero_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, default="./data/wan_features")
    p.add_argument("--demos_per_task", type=int, default=5,
                   help="Number of demos to extract per task (as proxy human demos)")
    p.add_argument("--extract_layer", type=int, default=15)
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--device", type=str, default="cuda:0")
    return p.parse_args()


def load_video_from_hdf5(hdf5_path, demo_key, num_frames=16):
    """Load video frames from LIBERO HDF5 and prepare for Wan."""
    with h5py.File(str(hdf5_path), 'r') as f:
        imgs = f['data'][demo_key]['obs']['agentview_rgb'][()]  # [T, H, W, C] uint8

    T = imgs.shape[0]

    # Sample frames uniformly
    if T >= num_frames:
        idx = np.linspace(0, T - 1, num_frames).astype(int)
    else:
        idx = np.arange(T)
        idx = np.concatenate([idx, np.full(num_frames - T, T - 1)])

    frames = imgs[idx]  # [F, H, W, C]

    # Convert to tensor [1, C, F, H, W] float [0, 1]
    video = torch.from_numpy(frames).permute(3, 0, 1, 2).float() / 255.0  # [C, F, H, W]

    # Resize to 256x256 for Wan
    video = F.interpolate(
        video.unsqueeze(0),  # [1, C, F, H, W]
        size=(num_frames, 256, 256),
        mode='trilinear',
        align_corners=False,
    )
    return video  # [1, C, F, H, W]


def main():
    args = parse_args()

    from step0_extract_wan_features import WanFeatureExtractor

    libero_dir = Path(args.libero_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load Wan extractor
    extractor = WanFeatureExtractor(args.wan_model_dir, args.extract_layer, args.device)

    # Process each task
    hdf5_files = sorted(libero_dir.glob("*.hdf5"))
    demo_index = {}

    for hdf5_path in hdf5_files:
        task_name = hdf5_path.stem.lower()
        task_dir = output_dir / task_name
        task_dir.mkdir(exist_ok=True)

        print(f"\nTask: {task_name}")

        with h5py.File(str(hdf5_path), 'r') as f:
            demo_keys = sorted(f['data'].keys())[:args.demos_per_task]

        demo_files = []
        for dk in demo_keys:
            out_file = f"{task_name}/{dk}.pt"
            out_path = output_dir / out_file

            if out_path.exists():
                print(f"  Skip {dk} (exists)")
                demo_files.append(out_file)
                continue

            try:
                video = load_video_from_hdf5(hdf5_path, dk, args.num_frames)
                features = extractor.extract(video, timestep=0.5)  # [1, N, 1536]
                torch.save(features[0].cpu(), out_path)  # [N, 1536]
                demo_files.append(out_file)
                print(f"  {dk}: {features.shape} -> {out_path}")
            except Exception as e:
                print(f"  FAIL {dk}: {e}")

        demo_index[task_name] = demo_files

    # Save demo index
    index_path = output_dir / "demo_index.json"
    with open(index_path, 'w') as f:
        json.dump(demo_index, f, indent=2)

    # Save CLIP embeddings placeholder
    emb_path = output_dir / "emb_clips.pt"
    torch.save({
        'robot': torch.randn(512),
        'human': torch.randn(512),
    }, emb_path)

    print(f"\n{'='*60}")
    print(f"Done. {sum(len(v) for v in demo_index.values())} features extracted.")
    print(f"Demo index: {index_path}")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()

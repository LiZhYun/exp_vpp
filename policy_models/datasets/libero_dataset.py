"""
LIBERO dataset adapter for VPP_Policy_DemoGoal.

Loads LIBERO-Spatial (or other suites) HDF5 files and produces batches
compatible with our training pipeline:
    - rgb_obs: {rgb_static, rgb_gripper} — robot camera images
    - actions: robot action sequence
    - demo_wan_features: precomputed Wan features from matched human demo
    - emb_clip: CLIP end-effector embedding
    - task_labels: integer task ID
    - emb_labels: integer embodiment ID

LIBERO HDF5 format (original):
    /data/demo_N/obs/agentview_rgb       [T, 128, 128, 3]
    /data/demo_N/obs/robot0_eye_in_hand_image  [T, 128, 128, 3]
    /data/demo_N/actions                  [T, 7]
    /data/demo_N/states                   [T, ...]
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class LIBERODemoGoalDataset(Dataset):
    """
    LIBERO dataset with human demo conditioning for cross-embodiment training.

    Each sample returns:
        rgb_obs: dict with rgb_static [T, C, H, W] and rgb_gripper [T, C, H, W]
        actions: [action_seq, 7] action chunk
        demo_wan_features: [N_tokens, 1536] from matched human demo
        emb_clip: [512] CLIP embedding
        task_labels: int
        emb_labels: int (1 for robot)
        lang_text: str task description
    """

    def __init__(
        self,
        hdf5_dir: str,
        wan_feature_dir: str,
        demo_index_path: str,
        action_chunk_size: int = 10,
        img_size: int = 224,
        max_episodes_per_task: int = 50,
        emb_clip_path: str = None,
    ):
        self.action_chunk_size = action_chunk_size
        self.img_size = img_size
        self.wan_dir = Path(wan_feature_dir)

        # Load demo index
        with open(demo_index_path) as f:
            self.demo_index = json.load(f)
        self.task_names = sorted(self.demo_index.keys())
        self.task_to_id = {name: i for i, name in enumerate(self.task_names)}

        # Load CLIP embeddings
        if emb_clip_path and os.path.exists(emb_clip_path):
            self.emb_clips = torch.load(emb_clip_path)
        else:
            self.emb_clips = {'robot': torch.zeros(512), 'human': torch.zeros(512)}

        # Index all episodes across all HDF5 files
        self.episodes = []  # list of (hdf5_path, demo_key, task_name)
        hdf5_dir = Path(hdf5_dir)
        hdf5_files = sorted(hdf5_dir.glob("*.hdf5"))

        for hdf5_path in hdf5_files:
            task_name = self._extract_task_name(hdf5_path)
            if task_name not in self.task_to_id:
                # Auto-add task if not in demo_index
                self.task_to_id[task_name] = len(self.task_to_id)

            with h5py.File(str(hdf5_path), 'r') as f:
                if 'data' in f:
                    demo_keys = sorted(f['data'].keys())[:max_episodes_per_task]
                    for dk in demo_keys:
                        self.episodes.append((str(hdf5_path), dk, task_name))

        print(f"LIBERO dataset: {len(self.episodes)} episodes across "
              f"{len(set(t for _, _, t in self.episodes))} tasks")

    def _extract_task_name(self, hdf5_path: Path) -> str:
        """Extract task name from filename (e.g., 'pick_up_the_alphabet_soup_...')."""
        stem = hdf5_path.stem
        # LIBERO files are named like: KITCHEN_SCENE1_put_the_...
        # Simplify to a cleaner task name
        return stem.lower().replace(' ', '_')

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        hdf5_path, demo_key, task_name = self.episodes[idx]

        with h5py.File(hdf5_path, 'r') as f:
            demo = f['data'][demo_key]
            obs = demo['obs']

            # Load images — LIBERO uses agentview_rgb and robot0_eye_in_hand_image
            # Shape: [T, H, W, C] uint8
            if 'agentview_rgb' in obs:
                static_imgs = obs['agentview_rgb'][()]
            elif 'agentview_image' in obs:
                static_imgs = obs['agentview_image'][()]
            else:
                # Try first available image key
                img_keys = [k for k in obs.keys() if 'image' in k.lower() or 'rgb' in k.lower()]
                static_imgs = obs[img_keys[0]][()] if img_keys else np.zeros((1, 128, 128, 3), dtype=np.uint8)

            if 'eye_in_hand_rgb' in obs:
                gripper_imgs = obs['eye_in_hand_rgb'][()]
            elif 'robot0_eye_in_hand_image' in obs:
                gripper_imgs = obs['robot0_eye_in_hand_image'][()]
            else:
                raise KeyError(
                    f"No gripper camera found in {hdf5_path}:{demo_key}. "
                    f"Available: {list(obs.keys())}"
                )

            # Load actions [T, 7]
            actions = demo['actions'][()]

        # Sample a random starting point for action chunk
        T = actions.shape[0]
        max_start = max(0, T - self.action_chunk_size)
        start = random.randint(0, max_start) if max_start > 0 else 0
        end = min(start + self.action_chunk_size, T)

        # Extract action chunk (pad if needed)
        action_chunk = actions[start:end]
        if action_chunk.shape[0] < self.action_chunk_size:
            pad = np.zeros((self.action_chunk_size - action_chunk.shape[0], actions.shape[1]))
            action_chunk = np.concatenate([action_chunk, pad], axis=0)

        # Get observation at start of chunk (single frame)
        static_img = static_imgs[start]  # [H, W, C]
        gripper_img = gripper_imgs[start]

        # Convert to tensor and resize
        static_tensor = self._process_image(static_img)
        gripper_tensor = self._process_image(gripper_img)

        # Load matched human demo Wan features
        demo_wan = self._load_demo_features(task_name)

        # Build sample
        sample = {
            "rgb_obs": {
                "rgb_static": static_tensor.unsqueeze(0),   # [1, C, H, W]
                "rgb_gripper": gripper_tensor.unsqueeze(0),  # [1, C, H, W]
            },
            "actions": torch.tensor(action_chunk, dtype=torch.float32),
            "demo_wan_features": demo_wan,
            "emb_clip": self.emb_clips.get('robot', torch.zeros(512)),
            "task_labels": torch.tensor(self.task_to_id.get(task_name, 0), dtype=torch.long),
            "emb_labels": torch.tensor(1, dtype=torch.long),  # robot
            "lang_text": task_name,
        }
        return sample

    def _process_image(self, img_np):
        """Convert numpy image [H, W, C] uint8 → tensor [C, H, W] float [0, 1]."""
        img = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0  # [C, H, W]
        if img.shape[1] != self.img_size or img.shape[2] != self.img_size:
            img = TF.resize(img, [self.img_size, self.img_size], antialias=True)
        return img

    def _load_demo_features(self, task_name):
        """Load random human demo Wan features for this task."""
        # Try exact match first
        if task_name in self.demo_index:
            demo_files = self.demo_index[task_name]
        else:
            # Fuzzy match
            matched = None
            for key in self.demo_index:
                if key in task_name or task_name in key:
                    matched = key
                    break
            if matched:
                demo_files = self.demo_index[matched]
            else:
                # Single-task fallback: use any available demo pool
                if len(self.demo_index) == 1:
                    demo_files = list(self.demo_index.values())[0]
                else:
                    return torch.zeros(16, 1536)

        chosen = random.choice(demo_files)
        feat_path = self.wan_dir / chosen
        if feat_path.exists():
            data = torch.load(feat_path, map_location='cpu')
            if isinstance(data, dict):
                tensors = [v for k, v in sorted(data.items()) if isinstance(v, torch.Tensor)]
                return torch.cat(tensors, dim=-1) if tensors else data.get('features', torch.zeros(16, 1536))
            return data
        return torch.zeros(16, 1536)


class LIBEROHumanDemoDataset(Dataset):
    """
    Human-only samples for disentanglement training.
    Each sample is a set of Wan features from a human demo with no actions.
    """

    def __init__(self, wan_feature_dir: str, demo_index_path: str, emb_clip_path: str = None):
        self.wan_dir = Path(wan_feature_dir)

        with open(demo_index_path) as f:
            self.demo_index = json.load(f)

        self.task_names = sorted(self.demo_index.keys())
        self.task_to_id = {name: i for i, name in enumerate(self.task_names)}

        if emb_clip_path and os.path.exists(emb_clip_path):
            self.emb_clips = torch.load(emb_clip_path)
        else:
            self.emb_clips = {'human': torch.zeros(512)}

        # Flatten all demos
        self.samples = []
        for task_name, demo_files in self.demo_index.items():
            for df in demo_files:
                self.samples.append((task_name, df))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        task_name, demo_file = self.samples[idx]
        feat_path = self.wan_dir / demo_file
        if feat_path.exists():
            data = torch.load(feat_path, map_location='cpu')
            if isinstance(data, dict):
                tensors = [v for k, v in sorted(data.items()) if isinstance(v, torch.Tensor)]
                wan_feat = torch.cat(tensors, dim=-1) if tensors else torch.zeros(16, 1536)
            else:
                wan_feat = data
        else:
            wan_feat = torch.zeros(16, 1536)

        return {
            "demo_wan_features": wan_feat,
            "emb_clip": self.emb_clips.get('human', torch.zeros(512)),
            "task_labels": torch.tensor(self.task_to_id.get(task_name, 0), dtype=torch.long),
            "emb_labels": torch.tensor(0, dtype=torch.long),  # human
            "is_human_only": True,
        }


class CombinedDataset(Dataset):
    """Combines robot LIBERO dataset with human demo dataset for joint training."""

    def __init__(self, robot_dataset: LIBERODemoGoalDataset, human_dataset: LIBEROHumanDemoDataset):
        self.robot = robot_dataset
        self.human = human_dataset

    def __len__(self):
        return len(self.robot) + len(self.human)

    def __getitem__(self, idx):
        if idx < len(self.robot):
            return self.robot[idx]
        else:
            return self.human[idx - len(self.robot)]

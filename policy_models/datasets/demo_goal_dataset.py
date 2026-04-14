"""
Dataset adapter that wraps CALVIN's base dataset to add demo goal features.

For each robot training sample, this adapter:
1. Loads the standard CALVIN data (rgb_obs, actions, lang)
2. Loads precomputed Wan features from a matched human demo (same task)
3. Loads CLIP end-effector embeddings and task/embodiment labels

The Wan features and demo-task matching are handled via a pre-built index:
  demo_index.json: {task_id: [list of .pt feature file paths]}

Usage:
  base_dataset = CalvinDataset(...)  # existing CALVIN dataset
  demo_dataset = DemoGoalDatasetWrapper(
      base_dataset=base_dataset,
      wan_feature_dir="path/to/cached_wan_features/",
      demo_index_path="path/to/demo_index.json",
      emb_clip_dir="path/to/emb_clips/",
  )
"""

import json
import os
import random
import torch
from torch.utils.data import Dataset
from pathlib import Path


class DemoGoalDatasetWrapper(Dataset):
    """
    Wraps a CALVIN-style dataset to add human demo features for training.

    Each __getitem__ returns the base sample augmented with:
    - demo_wan_features: [T, 1536] precomputed Wan DiT features from a human demo
    - emb_clip: [512] CLIP embedding of the agent's end-effector
    - task_labels: int task class ID
    - emb_labels: int embodiment ID (0=human, 1=robot)

    The dataset also supports yielding HUMAN-ONLY samples (for disentanglement)
    by setting include_human_samples=True. These samples have no actions.
    """

    def __init__(
        self,
        base_dataset: Dataset,
        wan_feature_dir: str,
        demo_index_path: str,
        emb_clip_path: str = None,
        task_label_key: str = 'lang_text',
        task_to_id: dict = None,
        calvin_to_task: dict = None,
        include_human_samples: bool = True,
    ):
        """
        Args:
            base_dataset: Existing CALVIN dataset returning dict with rgb_obs, actions, lang
            wan_feature_dir: Directory containing cached .pt files from step0
            demo_index_path: JSON mapping task_id → list of demo feature filenames
            emb_clip_path: Path to .pt file with CLIP embeddings per embodiment
            task_label_key: Key in base sample to extract task description
            task_to_id: Dict mapping task description → integer task ID
        """
        self.base = base_dataset
        self.wan_dir = Path(wan_feature_dir)
        self.emb_clip_path = emb_clip_path

        # Load demo index: {task_id: [filename1.pt, filename2.pt, ...]}
        with open(demo_index_path) as f:
            self.demo_index = json.load(f)

        # Task name → integer ID
        if task_to_id is not None:
            self.task_to_id = task_to_id
        else:
            # Auto-assign IDs from demo_index keys
            self.task_to_id = {k: i for i, k in enumerate(sorted(self.demo_index.keys()))}

        # CALVIN annotation → demo task mapping
        self.calvin_to_task = calvin_to_task or {}
        self.include_human_samples = include_human_samples

        # Pre-load CLIP embeddings if available
        if emb_clip_path and os.path.exists(emb_clip_path):
            clip_data = torch.load(emb_clip_path)
            self.emb_clips = clip_data  # {embodiment_name: [512] tensor}
        else:
            self.emb_clips = None

        # Build human-only sample list for disentanglement
        self.human_samples = []
        if include_human_samples:
            for task_key, demo_files in self.demo_index.items():
                task_id = self.task_to_id.get(task_key, 0)
                for demo_file in demo_files:
                    self.human_samples.append((task_id, demo_file))

    def __len__(self):
        if self.include_human_samples:
            return len(self.base) + len(self.human_samples)
        return len(self.base)

    def _is_human_sample(self, idx):
        return self.include_human_samples and idx >= len(self.base)

    def _get_human_sample(self, idx):
        """Return a human-only sample (for disentanglement, no actions)."""
        human_idx = idx - len(self.base)
        task_id, demo_file = self.human_samples[human_idx]
        feat_path = self.wan_dir / demo_file
        data = torch.load(feat_path, map_location='cpu')
        if isinstance(data, dict):
            if 'features' in data:
                wan_feat = data['features']
            else:
                tensors = [v for k, v in sorted(data.items()) if isinstance(v, torch.Tensor)]
                wan_feat = torch.cat(tensors, dim=-1) if tensors else torch.zeros(16, 1536)
        else:
            wan_feat = data

        human_clip = self.emb_clips.get('human', torch.zeros(512)) if self.emb_clips else torch.zeros(512)

        return {
            'demo_wan_features': wan_feat,
            'emb_clip': human_clip,
            'task_labels': torch.tensor(task_id, dtype=torch.long),
            'emb_labels': torch.tensor(0, dtype=torch.long),  # human = 0
            'is_human_only': True,
        }

    def _get_task_id(self, sample):
        """
        Extract task label from sample.
        Supports both exact match and keyword-based matching against demo index.
        """
        task_text = sample.get('lang_text', '')
        if isinstance(task_text, list):
            task_text = task_text[0]

        # Try exact match first
        if task_text in self.task_to_id:
            return self.task_to_id[task_text]

        # Keyword-based matching: find best matching task key
        task_text_lower = task_text.lower()
        for key in self.task_to_id:
            if key.lower() in task_text_lower or task_text_lower in key.lower():
                return self.task_to_id[key]

        # Fall back to CALVIN task annotation mapping if available
        if hasattr(self, 'calvin_to_task') and task_text in self.calvin_to_task:
            return self.task_to_id[self.calvin_to_task[task_text]]

        raise KeyError(
            f"Cannot map '{task_text}' to any task ID. "
            f"Known tasks: {list(self.task_to_id.keys())}"
        )

    def _load_random_demo(self, task_id):
        """Load Wan features from a random human demo of the same task."""
        task_key = None
        for k, v in self.task_to_id.items():
            if v == task_id:
                task_key = k
                break

        if task_key and task_key in self.demo_index:
            demo_files = self.demo_index[task_key]
            chosen = random.choice(demo_files)
            feat_path = self.wan_dir / chosen
            if feat_path.exists():
                data = torch.load(feat_path, map_location='cpu')
                # step0 saves dict {layer_idx: tensor}; extract and concat
                if isinstance(data, dict):
                    # Use the primary layer features, or concat all layers
                    if 'features' in data:
                        return data['features']  # [T, dim]
                    else:
                        # Concat all layer features along dim
                        tensors = [v for k, v in sorted(data.items()) if isinstance(v, torch.Tensor)]
                        if tensors:
                            return torch.cat(tensors, dim=-1)  # [T, sum_of_dims]
                elif isinstance(data, torch.Tensor):
                    return data  # Already a tensor
                raise ValueError(f"Unexpected Wan feature format in {feat_path}: {type(data)}")

        raise FileNotFoundError(
            f"No human demo found for task_id={task_id} (task_key={task_key}). "
            f"Available tasks: {list(self.demo_index.keys())}"
        )

    def __getitem__(self, idx):
        # Human-only samples for disentanglement
        if self._is_human_sample(idx):
            return self._get_human_sample(idx)

        sample = self.base[idx]

        # Task ID
        task_id = self._get_task_id(sample)
        sample['task_labels'] = torch.tensor(task_id, dtype=torch.long)

        # Embodiment label (robot data = 1)
        sample['emb_labels'] = torch.tensor(1, dtype=torch.long)

        # Load matched human demo Wan features
        sample['demo_wan_features'] = self._load_random_demo(task_id)

        # CLIP end-effector embedding
        if self.emb_clips is not None:
            sample['emb_clip'] = self.emb_clips.get('robot', torch.zeros(512))
        else:
            sample['emb_clip'] = torch.zeros(512)

        return sample


def build_demo_index(wan_feature_dir: str, output_path: str):
    """
    Utility: Build demo_index.json from a directory of cached Wan features.

    Expected directory structure:
        wan_feature_dir/
            task_name_1/
                demo_001.pt
                demo_002.pt
            task_name_2/
                demo_001.pt
    """
    wan_dir = Path(wan_feature_dir)
    index = {}
    for task_dir in sorted(wan_dir.iterdir()):
        if task_dir.is_dir():
            task_name = task_dir.name
            pt_files = sorted([f.name for f in task_dir.glob("*.pt")])
            if pt_files:
                index[task_name] = [f"{task_name}/{f}" for f in pt_files]

    with open(output_path, 'w') as f:
        json.dump(index, f, indent=2)
    print(f"Built demo index: {len(index)} tasks, "
          f"{sum(len(v) for v in index.values())} demos → {output_path}")

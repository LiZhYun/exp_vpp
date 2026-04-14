# ================================================================================
# step2_prepare_json.py - Robot Demonstration Data Preprocessing for Action Model Training
# ================================================================================
# This script processes robot demonstration data to prepare it for action model training.
# It performs several critical tasks:
# 1. Loads robot trajectory data from multiple datasets
# 2. Creates temporal subsequences from continuous demonstrations
# 3. Computes normalization statistics (percentiles) for states and actions
# 4. Converts absolute actions to relative actions (deltas)
# 5. Organizes data into unified JSON files for training
#
# The output is used by the action model training script to learn inverse dynamics.
# ================================================================================

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple
from tqdm import tqdm
import torch
import random
import imageio
from decord import VideoReader, cpu
from accelerate.logging import get_logger
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset
from torchvision import transforms
from typing_extensions import override
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import json
# from finetune.constants import LOG_LEVEL, LOG_NAME
import numpy as np

def load_and_process_ann_file(data_root, ann_file, sequence_interval=1, start_interval=4, dataset_name='xhand_1024_v2', sequence_length=8):
    """
    Process a single annotation file to extract temporal subsequences.
    
    This function is the core of the data preprocessing pipeline. It:
    1. Loads robot trajectory data from JSON files
    2. Creates multiple overlapping subsequences from each trajectory
    3. Extracts corresponding states and actions for each subsequence
    4. Converts to relative actions (action deltas from current state)
    
    Args:
        data_root (str): Root directory containing the dataset
        ann_file (str): Path to the annotation JSON file
        sequence_interval (int): Interval between frames in a sequence (temporal downsampling)
        start_interval (int): Interval between sequence start points (overlapping)
        dataset_name (str): Name of the dataset for identification
        sequence_length (int): Number of frames per sequence
        
    Returns:
        samples (list): List of processed sequence samples, each containing:
            - dataset_name: Source dataset identifier
            - ann_file: Original annotation file path
            - episode_id: Unique trajectory identifier
            - frame_ids: List of frame indices in the sequence
            - states: Robot state at sequence start
            - actions: Relative action sequence (delta from initial state)
    """
    samples = []
    
    try:
        # Load trajectory annotation
        with open(f'{data_root}/{ann_file}', "r") as f:
            ann = json.load(f)
    except:
        print(f'skip {ann_file}')
        return samples
    
    try:
        # Determine trajectory length
        n_frames = len(ann['action'])
    except:
        n_frames = ann['video_length']

    # ================================================================================
    # Temporal Subsequence Generation
    # ================================================================================
    # Create multiple overlapping subsequences from each trajectory
    # This increases training data and provides different temporal contexts
    
    # sequence_interval = 1  # Take every N frames (temporal downsampling)
    # start_interval = 4     # Start a new sequence every N frames (overlap control)
    
    # Create base frame indices for a sequence
    base_idx = np.arange(0, sequence_length) * sequence_interval
    max_idx = np.ones_like(base_idx) * (n_frames - 1)  # Clamp to trajectory bounds
    
    # Generate overlapping sequences by sliding the start point
    for start_frame in range(0, n_frames, start_interval):
        # Calculate frame indices for this sequence
        idx = base_idx + start_frame
        idx = np.minimum(idx, max_idx)  # Ensure we don't exceed trajectory length
        idx = idx.tolist()
        
        # Only keep sequences of the desired length
        if len(idx) == sequence_length:
            sample = dict()
            sample['dataset_name'] = dataset_name
            sample['ann_file'] = ann_file
            sample['episode_id'] = ann['episode_id']
            sample['frame_ids'] = idx
            
            # ================================================================================
            # State and Action Extraction
            # ================================================================================
            # Extract robot state at the beginning of the sequence (for conditioning)
            sample['states'] = np.array(ann['states'])[idx[0]:idx[0]+1]  # Single state
            
            # Extract action sequence corresponding to the frame indices
            sample['actions'] = np.array(ann['actions'])[idx]  # Action sequence
            
            samples.append(sample)

    return samples

def init_anns(dataset_root, data_dir):
    """
    Initialize annotation file list for a dataset.
    
    Args:
        dataset_root (str): Root directory of the dataset
        data_dir (str): Subdirectory containing annotation files (e.g., 'annotation/train')
        
    Returns:
        ann_files (list): List of annotation file paths
    """
    final_path = f'{dataset_root}/{data_dir}'
    ann_files = [os.path.join(data_dir, f) for f in os.listdir(final_path) if f.endswith('.json')]
    # data_dir = f'{dataset_root}/{data_dir}'
    # ann_files = [f for f in os.listdir(data_dir) if f.endswith('.json')]
    return ann_files

def init_sequences(data_root, ann_files, sequence_interval, start_interval, dataset_name, sequence_length):
    """
    Process all annotation files in parallel to extract sequences.
    
    Uses ThreadPoolExecutor for efficient parallel processing of large datasets.
    
    Args:
        data_root (str): Root data directory
        ann_files (list): List of annotation files to process
        sequence_interval (int): Frame interval within sequences
        start_interval (int): Start interval between sequences
        dataset_name (str): Dataset identifier
        sequence_length (int): Frames per sequence
        
    Returns:
        samples (list): Combined list of all processed sequences
    """
    samples = []
    
    # Process files in parallel for speed
    with ThreadPoolExecutor(32) as executor:
        future_to_ann_file = {
            executor.submit(load_and_process_ann_file, data_root, ann_file, sequence_interval, start_interval, dataset_name, sequence_length): ann_file 
            for ann_file in ann_files
        }
        
        # Collect results as they complete
        for future in tqdm(as_completed(future_to_ann_file), total=len(ann_files)):
            samples.extend(future.result())
            
    return samples

# ================================================================================
# Main Data Processing Pipeline
# ================================================================================

if __name__ == "__main__":
    # ================================================================================
    # Configuration
    # ================================================================================
    # Specify which datasets to combine for training
    dataset_names = 'xbot_0407+xbot_0409+xbot_0410'
    sequence_length = 8      # Number of frames per training sequence
    is_50hz = []            # Datasets recorded at 50Hz (need downsampling)
    trajs_each_demo = 1     # Number of trajectories to use per demonstration

    dataset_names = dataset_names.split('+')
    skip = 1  # Temporal downsampling factor

    # Process both training and validation splits
    for data_type in ['val', 'train']:
        
        samples_all = []     # All processed sequences
        ann_files_all = []   # All annotation files
        
        # ================================================================================
        # Multi-Dataset Processing
        # ================================================================================
        for dataset_name in dataset_names:
            data_save_path = '/localssd/gyj/data0924/opensource_robotdata'
            data_dir = f'annotation/{data_type}'
            data_root = f'{data_save_path}/{dataset_name}'
            
            # Configure sampling parameters based on dataset characteristics
            if 'xhand_1125' in dataset_name:
                # Special handling for high-frequency data
                sequence_interval = int(skip * 5)  # More aggressive downsampling
                start_interval = 3
            else:
                # Standard sampling for most datasets
                sequence_interval = skip
                start_interval = 1

            # Load annotation files for this dataset
            ann_files = init_anns(data_root, data_dir)
            
            # Filter for high-frequency datasets if needed
            if dataset_name in is_50hz:
                ann_files = [f for f in ann_files if int(f.split('/')[-1].split('.')[0]) % trajs_each_demo == 0]
            
            ann_files_all.extend(ann_files)
            
            # Process all trajectories in this dataset
            samples = init_sequences(data_root, ann_files, sequence_interval, start_interval, dataset_name, sequence_length)
            print(f'{dataset_name} {len(samples)} samples')
            samples_all.extend(samples)
        
        # ================================================================================
        # Normalization Statistics Calculation
        # ================================================================================
        # Compute percentile-based normalization statistics for robust scaling
        # This is crucial for training stability - it handles outliers better than mean/std
        
        print("########################### state ###########################")
        print(np.array(samples_all[0]['actions']).shape)
        print(np.array(samples_all[0]['states']).shape)
        
        # Collect all states from all sequences
        state_all = [samples['states'] for samples in samples_all]
        state_all = np.array(state_all)
        print(state_all.shape)
        state_all = state_all.reshape(-1, state_all.shape[-1])
        
        # Calculate 1st and 99th percentiles for robust normalization
        # This clips extreme outliers while preserving the main data distribution
        state_01 = np.percentile(state_all, 1, axis=0)
        state_99 = np.percentile(state_all, 99, axis=0)
        print('state_01:', state_01)
        print('state_99:', state_99)

        print("########################### action ###########################")
        
        # ================================================================================
        # Convert to Relative Actions
        # ================================================================================
        # Convert absolute actions to relative actions (deltas from current state)
        # This is crucial for generalization - the model learns action changes, not absolute positions
        action_all = [samples['actions'] - samples['states'] for samples in samples_all]
        action_all = np.array(action_all)
        print(action_all.shape)
        action_all = action_all.reshape(-1, action_all.shape[-1])
        
        # Calculate percentiles for action deltas
        action_01 = np.percentile(action_all, 1, axis=0)
        action_99 = np.percentile(action_all, 99, axis=0)
        print('action_01:', action_01)
        print('action_99:', action_99)

        # ================================================================================
        # Data Cleanup and Export
        # ================================================================================
        # Remove raw state and action data to save memory
        # (We only need the frame indices and metadata for loading during training)
        for samples in samples_all:
            del samples['states']
            del samples['actions']

        # Shuffle samples for better training dynamics
        import random
        random.shuffle(samples_all)
        print('step_num', data_type, len(samples_all))
        print('traj_num', data_type, len(ann_files_all))

        # ================================================================================
        # Save Processed Data
        # ================================================================================
        date = '0413_xbot'
        
        # Create output directory
        os.makedirs(f'{data_save_path}/annotation_all/{date}_interval{skip}/', exist_ok=True)
        
        # Save processed sequences
        with open(f'{data_save_path}/annotation_all/{date}_interval{skip}/{data_type}_all.json', 'w') as f:
            json.dump(samples_all, f, indent=4)
        
        # Save normalization statistics for use during training
        stat = {
            'state_01': state_01.tolist(),    # 1st percentile for states
            'state_99': state_99.tolist(),    # 99th percentile for states
            'action_01': action_01.tolist(),  # 1st percentile for action deltas
            'action_99': action_99.tolist()   # 99th percentile for action deltas
        }
        with open(f'{data_save_path}/annotation_all/{date}_interval{skip}/{data_type}data.json', 'w') as f:
            json.dump(stat, f)

# ================================================================================
# Output Files Explanation
# ================================================================================
# This script produces:
# 1. {train/val}_all.json: Processed sequences with frame indices and metadata
# 2. {train/val}data.json: Normalization statistics for robust scaling
#
# These files are then used by the action model training script to:
# - Load video sequences and corresponding actions
# - Normalize states and actions using the computed percentiles
# - Train the diffusion policy to predict action sequences
# ================================================================================
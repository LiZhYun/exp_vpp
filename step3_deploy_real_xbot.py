# ================================================================================
# step3_deploy_real_xbot.py - VPP Real-time Deployment for XBot Robot
# ================================================================================
# This script demonstrates how to deploy a trained VPP model for real-time robot control.
# It shows the complete inference pipeline from observations to executable actions:
# 1. Multi-camera observation processing
# 2. Real-time video feature extraction
# 3. Action sequence prediction via diffusion sampling
# 4. Action post-processing and normalization
# 5. Conversion from relative to absolute actions
#
# The XbotAgent class encapsulates all functionality needed for deployment
# and can be easily integrated into robot control systems.
# ================================================================================

from collections import Counter, defaultdict
import json
import logging
import os
from pathlib import Path
import sys
import time
# import calvin_env

from typing import Union
import importlib
# This is for using the locally installed repo clone when using slurm
sys.path.insert(0, Path(__file__).absolute().parents[1].as_posix())
import hydra
import numpy as np
# from pytorch_lightning import seed_everything
# from termcolor import colored
import torch
from tqdm.auto import tqdm
import wandb
import torch.distributed as dist

from torchvision import transforms
import matplotlib.pyplot as plt
import numpy as np
import time
import math
import os
import imageio
from scipy.spatial.transform import Rotation as R  

class XbotAgent():
    """
    Real-time deployment agent for XBot robot using trained VPP model.
    
    This class handles the complete inference pipeline:
    1. Model loading and initialization
    2. Multi-camera observation processing  
    3. Real-time action prediction
    4. Action normalization and post-processing
    5. Conversion from relative to absolute actions
    
    The agent is designed for real-time performance and can be easily
    integrated into robot control loops.
    """
    
    def __init__(self):
        """
        Initialize the XBot agent with trained VPP model.
        
        This loads the model configuration, weights, and normalization statistics
        required for real-time inference.
        """
        # ================================================================================
        # Configuration Loading
        # ================================================================================
        from hydra import compose, initialize
        from omegaconf import OmegaConf
        
        # Load training configuration
        with initialize(config_path="conf", job_name="VPP_xbot_train.yaml"):
            cfg = compose(config_name="VPP_xbot_train.yaml")
        # print(f"Training with the following config:\n{OmegaConf.to_yaml(cfg)}")
        
        self.cfg = cfg
        ckpt = cfg.ckpt_path
        
        # ================================================================================
        # Model Loading and Initialization
        # ================================================================================
        # Load trained model weights
        state_dict = torch.load(ckpt, map_location='cpu')
        device = 'cuda:0'
        
        # Initialize model with correct device
        cfg.model.device = device
        self.model = hydra.utils.instantiate(cfg.model)
        self.model.load_state_dict(state_dict['model'])
        
        # Move to GPU and set to evaluation mode
        self.model = self.model.to(device)
        self.model.eval()
        print('Model loaded')   
        
        # ================================================================================
        # Normalization Statistics Setup
        # ================================================================================
        # Load action and state normalization bounds computed during training
        # These are crucial for proper action scaling and robot safety
        args = cfg.dataset_args
        self.args = args
        
        # Action bounds (1st and 99th percentiles from training data)
        self.a_min = np.array(args.action_01)[None, :]  # Minimum action values
        self.a_max = np.array(args.action_99)[None, :]  # Maximum action values
        
        # State bounds (1st and 99th percentiles from training data)
        self.s_min = np.array(args.state_01)[None, :]   # Minimum state values
        self.s_max = np.array(args.state_99)[None, :]   # Maximum state values
        
        print(f"action min: {self.a_min.shape}, action max: {self.a_max.shape}")

    def run_3image(self, image1, image2, image3, text, state):
        """
        Run inference with 3-camera setup for XBot robot.
        
        This is the main inference function that processes multi-camera observations
        and text instructions to generate action predictions.
        
        Args:
            image1 (torch.Tensor): First camera view [batch, frames, channels, height, width]
            image2 (torch.Tensor): Second camera view (e.g., gripper camera)
            image3 (torch.Tensor): Third camera view (e.g., side view)
            text (str): Natural language instruction
            state (np.ndarray): Current robot proprioceptive state [batch, state_dim]
            
        Returns:
            actions (np.ndarray): Predicted action sequence [batch, seq_len, action_dim]
        """
        # ================================================================================
        # Observation Preparation
        # ================================================================================
        # Prepare observation dictionary in the format expected by the model
        obs = dict()
        rgb_obs = {
            'rgb_static': image1,    # Static/overhead camera
            'rgb_gripper': image2,   # Gripper-mounted camera
            'rgb_gripper2': image3   # Additional camera view
        }
        obs['rgb_obs'] = rgb_obs

        # ================================================================================
        # State Normalization
        # ================================================================================
        # Normalize proprioceptive state using training statistics
        # This ensures the model receives inputs in the same range as during training
        state = self.normalize_bound(state, self.s_min, self.s_max)
        obs['state_obs'] = torch.from_numpy(state).float()

        # ================================================================================
        # Goal Specification
        # ================================================================================
        # Prepare language goal instruction
        goal = dict()
        goal["lang_text"] = text

        # ================================================================================
        # Action Prediction
        # ================================================================================
        # Run the VPP model to predict action sequence
        # This includes:
        # 1. Video feature extraction from multi-camera input
        # 2. Text encoding with CLIP
        # 3. Diffusion-based action prediction
        actions = self.model.step_real(obs, goal)

        # Convert to numpy for post-processing
        actions = actions.detach().cpu().numpy()

        return actions

    def normalize_bound(
        self,
        data: np.ndarray,
        data_min: np.ndarray,
        data_max: np.ndarray,
        clip_min: float = -1,
        clip_max: float = 1,
        eps: float = 1e-8,
    ) -> np.ndarray:
        """
        Normalize data to specified bounds using percentile-based scaling.
        
        This function implements robust normalization that handles outliers better
        than standard z-score normalization. It scales data from [data_min, data_max]
        to [clip_min, clip_max].
        
        Args:
            data: Input data to normalize
            data_min: Minimum values (typically 1st percentile from training)
            data_max: Maximum values (typically 99th percentile from training)
            clip_min: Target minimum value (default: -1)
            clip_max: Target maximum value (default: 1)
            eps: Small epsilon to avoid division by zero
            
        Returns:
            Normalized data clipped to [clip_min, clip_max]
        """
        ndata = 2 * (data - data_min) / (data_max - data_min + eps) - 1
        return np.clip(ndata, clip_min, clip_max)

    def denormalize_bound(
        self,
        data: np.ndarray,
        data_min: np.ndarray,
        data_max: np.ndarray,
        clip_min: float = -1,
        clip_max: float = 1,
        eps=1e-8,
    ) -> np.ndarray:
        """
        Denormalize data from normalized bounds back to original scale.
        
        This is the inverse operation of normalize_bound, converting from
        [clip_min, clip_max] back to [data_min, data_max].
        
        Args:
            data: Normalized data to denormalize
            data_min: Original minimum values
            data_max: Original maximum values
            clip_min: Current minimum value (default: -1)
            clip_max: Current maximum value (default: 1)
            eps: Small epsilon to avoid numerical issues
            
        Returns:
            Denormalized data in original scale
        """
        clip_range = clip_max - clip_min
        rdata = (data - clip_min) / clip_range * (data_max - data_min) + data_min
        return rdata

    def caculate_absolute_action(self, action_delta, state):
        """
        Convert relative actions (deltas) to absolute actions.
        
        The VPP model predicts relative actions (changes from current state)
        rather than absolute positions. This function converts these deltas
        back to absolute actions that can be executed by the robot.
        
        Args:
            action_delta (np.ndarray): Predicted relative actions (normalized)
            state (np.ndarray): Current robot state
            
        Returns:
            Absolute actions ready for robot execution
        """
        # ================================================================================
        # Denormalize Action Deltas
        # ================================================================================
        # Convert normalized action deltas back to original scale
        action_delta = self.denormalize_bound(action_delta, self.a_min, self.a_max)

        # ================================================================================
        # Convert to Absolute Actions
        # ================================================================================
        # Add deltas to current state to get absolute target positions
        return action_delta + state

    def process_action_xbot(self, label, frame_ids, rel=False):
        """
        Process actions from dataset format for comparison/validation.
        
        This function extracts and processes actions from the dataset format,
        useful for testing and validation during deployment.
        
        Args:
            label (dict): Dataset label containing states and actions
            frame_ids (list): Frame indices to extract
            rel (bool): Whether to return relative actions
            
        Returns:
            tuple: (action_scaled, state_scaled) - Normalized actions and states
        """
        # ================================================================================
        # Data Extraction
        # ================================================================================
        num_frames = len(frame_ids)
        frame_ids = frame_ids[:int(self.args.num_frames)]  # Limit to model's sequence length
        
        # Extract states and actions for specified frames
        states = np.array(label['states'])[frame_ids]  # Robot states
        command = np.array(label['actions'])[frame_ids]  # Robot actions

        # print(f'states: {states.shape}, actions: {command.shape}')

        # ================================================================================
        # Relative Action Computation
        # ================================================================================
        # Get current state (first frame)
        state = states[0:1]  # Current state

        # Extract action dimension
        a_dim = command.shape[-1]
        action_base = state[:, :a_dim]  # Current position baseline
        
        # Convert to relative actions (deltas from current position)
        actions = command - action_base

        # ================================================================================
        # Normalization
        # ================================================================================
        # Apply the same normalization used during training
        action_scaled = self.normalize_bound(actions, self.a_min, self.a_max)
        state_scaled = self.normalize_bound(state, self.s_min, self.s_max)
        
        return torch.from_numpy(action_scaled).float(), torch.from_numpy(state_scaled).float()


# ================================================================================
# Video Loading Utilities
# ================================================================================

from decord import VideoReader, cpu

def _load_video(video_path, frame_ids):
    """
    Load video frames from file for testing/validation.
    
    This function loads specific frames from a video file and performs
    basic preprocessing (cropping, resizing) to match the format expected
    by the VPP model.
    
    Args:
        video_path (str): Path to video file
        frame_ids (list): List of frame indices to load
        
    Returns:
        frame_data (np.ndarray): Loaded video frames
    """
    # ================================================================================
    # Video Loading
    # ================================================================================
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
    
    # Validate frame indices
    assert (np.array(frame_ids) < len(vr)).all()
    assert (np.array(frame_ids) >= 0).all()
    
    vr.seek(0)
    frame_data = vr.get_batch(frame_ids).asnumpy()  # (frame, h, w, c)
    
    # ================================================================================
    # Basic Preprocessing
    # ================================================================================
    # Apply central cropping to make frames square (if needed)
    h, w = frame_data.shape[1], frame_data.shape[2]
    if h > w:
        margin = (h - w) // 2
        frame_data = frame_data[:, margin:margin + w]
    elif w > h:
        margin = (w - h) // 2
        frame_data = frame_data[:, :, margin:margin + h]
    
    # Note: Resizing to 256x256 would be done here if needed
    # frame_data = torch.tensor(frame_data).permute(0, 3, 1, 2) # (l, c, h, w)
    # frame_data = torch.nn.functional.interpolate(frame_data, size=(256, 256), mode='bilinear', align_corners=False)

    return frame_data

# ================================================================================
# Testing and Validation Example
# ================================================================================

if __name__ == "__main__":
    """
    Example usage showing how to test the deployed agent on recorded data.
    
    This demonstrates:
    1. Loading a trained VPP agent
    2. Processing recorded demonstration data
    3. Running inference and comparing with ground truth
    4. Converting relative to absolute actions
    """
    # @hydra.main(config_path="../conf", config_name="config_abc")

    # ================================================================================
    # Agent Initialization
    # ================================================================================
    agent = XbotAgent()
    
    # ================================================================================
    # Test Data Loading
    # ================================================================================
    # Load a test trajectory for validation
    test_dataset = '/localssd/gyj/opensource_robotdata/xbot_0407'
    test_idx = 1020  # Specific trajectory to test
    
    # Load multi-camera videos
    video_file1 = f'{test_dataset}/videos/val/{test_idx}/0.mp4'  # Camera 0
    video_file2 = f'{test_dataset}/videos/val/{test_idx}/1.mp4'  # Camera 1
    video_file3 = f'{test_dataset}/videos/val/{test_idx}/2.mp4'  # Camera 2
    
    # Load trajectory metadata
    json_file = f'{test_dataset}/annotation/val/{test_idx}.json'
    with open(json_file) as f:
        data = json.load(f)
        length = data["video_length"]
        states = data["states"]

    # ================================================================================
    # Video Preprocessing
    # ================================================================================
    # Load and preprocess videos from all cameras
    frames = _load_video(video_file1, list(range(length)))
    frames = frames.astype(np.uint8)
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (l, c, h, w)
    frames = frames.float() / 255 * 2 - 1  # Normalize to [-1, 1]
    print('frames_all:', frames.shape)

    frames2 = _load_video(video_file2, list(range(length)))
    frames2 = frames2.astype(np.uint8)
    frames2 = torch.from_numpy(frames2).permute(0, 3, 1, 2)  # (l, c, h, w)
    frames2 = frames2.float() / 255 * 2 - 1
    print('frames_all:', frames2.shape)

    frames3 = _load_video(video_file3, list(range(length)))
    frames3 = frames3.astype(np.uint8)
    frames3 = torch.from_numpy(frames3).permute(0, 3, 1, 2)  # (l, c, h, w)
    frames3 = frames3.float() / 255 * 2 - 1
    print('frames_all:', frames3.shape)
    
    # ================================================================================
    # Step-by-Step Inference Testing
    # ================================================================================
    # Test inference at each timestep in the trajectory
    for idx in range(length - 1):
        # ================================================================================
        # Prepare Current Observations
        # ================================================================================
        # Extract single frame from each camera
        image1 = frames[idx:idx+1]
        image1 = image1.unsqueeze(0)  # Add batch dimension
        image2 = frames2[idx:idx+1]
        image2 = image2.unsqueeze(0)
        image3 = frames3[idx:idx+1]
        image3 = image3.unsqueeze(0)

        print(idx)
        
        # ================================================================================
        # Load Ground Truth Data
        # ================================================================================
        with open(json_file) as f:
            data = json.load(f)
            text = data['texts'][0]  # Task instruction
            
            # Process ground truth actions for comparison
            true_action, _ = agent.process_action_xbot(data, [idx], rel=True)
            
            print('true_action:', true_action.shape)
            print('true_action:', true_action[0, 0:7], true_action[0, 19:26])
        
        # ================================================================================
        # Run Inference
        # ================================================================================
        with torch.no_grad():
            # Prepare current state
            state = np.array(states)[idx:idx+1][None, :]  # (1, 1, 38)
            print(image1.shape, image2.shape, image3.shape, text, state.shape)
            # Expected shapes: torch.Size([1, 1, 3, 256, 256]) for each image
            
            # Run VPP inference
            predicted_action = agent.run_3image(image1, image2, image3, text, state)
        
        print('predicted_action:', predicted_action.shape)
        print('predicted_action:', predicted_action[0, 0, 0:7], predicted_action[0, 0, 19:26])

        # ================================================================================
        # Action Post-processing
        # ================================================================================
        print(predicted_action[0].shape, state[0].shape)
        
        # Convert relative actions to absolute actions
        final_action = agent.caculate_absolute_action(action_delta=predicted_action[0], state=state[0])
        print('final_action:', final_action.shape)
        print('##################')

# ================================================================================
# Integration Notes for Real Robot Deployment
# ================================================================================
# To integrate this agent with a real robot:
# 
# 1. Replace the video loading with real-time camera capture
# 2. Replace the state loading with real robot proprioceptive feedback
# 3. Add safety checks and action clipping for robot limits
# 4. Implement proper error handling and recovery
# 5. Add real-time performance monitoring
# 
# Example integration structure:
# ```python
# while robot.is_running():
#     # Get current observations
#     images = robot.get_camera_images()  # Multi-camera capture
#     state = robot.get_current_state()   # Proprioceptive state
#     instruction = get_current_task()    # Language instruction
#     
#     # Predict actions
#     actions = agent.run_3image(*images, instruction, state)
#     
#     # Safety checks and execution
#     safe_actions = robot.apply_safety_checks(actions)
#     robot.execute_actions(safe_actions)
# ```
# ================================================================================
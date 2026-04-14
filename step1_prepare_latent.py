# ================================================================================
# step1_prepare_latent.py - VPP Video Latent Preprocessing Script
# ================================================================================
# This script processes raw robot demonstration data (HDF5 format) and converts it
# into the format required for VPP training. It performs several key operations:
# 1. Loads robot trajectory data from HDF5 files (images, states, actions)
# 2. Preprocesses video frames (cropping, resizing, normalization)
# 3. Encodes videos into latent space using Stable Video Diffusion VAE
# 4. Organizes data into train/val splits with proper directory structure
# 5. Creates annotation JSON files with metadata
# ================================================================================

# import tensorflow_datasets as tfds
import cv2
import mediapy
import os
import random
import math
from diffusers.models import AutoencoderKL
# from decord import VideoReader, cpu
import mediapy
import torch
import numpy as np
import json
# vae = AutoencoderKL.from_pretrained("/home/disk2/gyj/llm/stable-diffusion-xl-base-1.0", subfolder="vae").to("cuda")
from diffusers.models import AutoencoderKL,AutoencoderKLTemporalDecoder
import mediapy
# vae = AutoencoderKL.from_pretrained("/cephfs/shared/llm/stable-diffusion-xl-base-1.0", subfolder="vae").to("cuda")

def load_hdf5(dataset_path):
    """
    Load robot demonstration data from HDF5 file format.
    
    This function extracts all the necessary components from a robot trajectory:
    - Robot joint positions (arm, hand, waist, neck)
    - End-effector poses
    - Actions taken by the robot
    - Multi-camera video observations
    - Text instructions
    
    Args:
        dataset_path (str): Path to the HDF5 file containing robot data
        
    Returns:
        tuple: (arm_qpos, hand_qpos, arm_end_pose, waist_qpos, neck_qpos, 
                action, all_cam_videos, text)
    """
    global compressed
    # dataset_path = os.path.join(dataset_dir, dataset_name + '.hdf5')
    if not os.path.isfile(dataset_path):
        print(f'Dataset does not exist at \n{dataset_path}\n')
        exit()

    with h5py.File(dataset_path, 'r') as root:
        # Check if images are compressed (JPEG encoding)
        compressed = root.attrs.get('compress', False)
        
        # Load robot proprioceptive observations
        arm_qpos = root['/observations/arm_qpos'][()]        # Arm joint positions
        hand_qpos = root['/observations/hand_qpos'][()]      # Hand joint positions
        arm_end_pose = root['/observations/arm_end_pose'][()]  # End-effector pose (position + orientation)
        waist_qpos = root['/observations/waist_qpos'][()]    # Waist joint position
        neck_qpos = root['/observations/neck_qpos'][()]      # Neck joint position
        
        # Load robot actions (what the robot actually did)
        action = root['/action'][()]
        
        # Load text instructions for the task
        text = root['/text'][()]
        # print(str(text))
        # print(str(text[0])[2:-1])
        
        # Load multi-camera video observations
        image_dict = dict()
        for cam_name in root[f'/observations/images/'].keys():
            image_dict[cam_name] = root[f'/observations/images/{cam_name}'][()]
            # print(image_dict[cam_name][0].shape)
    
    # Sort camera names for consistent ordering
    cam_names = list(image_dict.keys())
    cam_names = sorted(cam_names)
    all_cam_videos = {}
    
    # Decompress images if they were stored compressed
    if compressed:
        for cam_name in cam_names:
            # Each row is a JPEG-encoded image that needs to be decoded
            decompressed_image = np.array([cv2.imdecode(row,1) for row in image_dict[cam_name]])
            # print(decompressed_image.shape)
            all_cam_videos[cam_name] = decompressed_image
    else:
        # Images are stored uncompressed
        for cam_name in cam_names:
            all_cam_videos[cam_name] = image_dict[cam_name]
        
    return arm_qpos, hand_qpos, arm_end_pose, waist_qpos, neck_qpos, action, all_cam_videos, text



############## Raw data paths (teleoperation hdf5 files) ###############
# Configuration for data paths and task names
# These paths point to where the raw robot demonstration data is stored
raw_data_path = 'xhand'
# raw_data_path = ['']
# task_name = "xbot_0318_cloth"
# task_name = "xbot_0318"
task_name = "xbot_0417"
# task_name = "xbot_0407"
# xbot/opensource_robotdata/xbot_0318
dir = f'./xbot/opensource_robotdata/{task_name}'

############## Saved paths ###############
# Create directory structure for processed data
# This follows the VPP expected format:
# - videos/: Original videos in MP4 format  
# - latent_videos/: VAE-encoded latent representations
# - annotation/: JSON metadata files
video_dir = os.path.join(dir, 'videos')
latent_video_dir = os.path.join(dir, 'latent_videos')
anno_dir = os.path.join(dir, 'annotation')
os.makedirs(video_dir, exist_ok=True)
os.makedirs(latent_video_dir, exist_ok=True)
os.makedirs(anno_dir, exist_ok=True)


import h5py

# ================================================================================
# File Discovery and Organization
# ================================================================================
# Find all HDF5 files in the raw data directory and organize them
raw_file = []
subfolder = os.listdir(raw_data_path)
subfolder.sort()

# Filter subfolders based on content type
# subfolder = [f for f in subfolder if 'cloths' in f]
# subfolder = [f for f in subfolder if 'cloths'not in f][:6]
subfolder = [f for f in subfolder if 'cloths'not in f][6:]

# Specific trajectory selection (can be customized)
subfolder = ['1041601','1041701']
# subfolder = ['1042102']
# subfolder = ['1041001']
# subfolder = ['1040901', 'xbot_0408_v1']
# subfolder = ['1040301']
print(subfolder)

# Collect all HDF5 files from selected subfolders
for sub in subfolder:
    sub_path = os.path.join(raw_data_path, sub)
    sub_raw_file = os.listdir(sub_path)
    sub_raw_file = [f for f in sub_raw_file if f.endswith('.hdf5')]
    sub_raw_file.sort()
    sub_raw_file = [os.path.join(sub_path, f) for f in sub_raw_file]
    raw_file += sub_raw_file

# raw_file = os.listdir(raw_data_path)
# raw_file = [f for f in raw_file if f.endswith('.hdf5')]
# raw_file.sort()
# raw_file = [os.path.join(raw_data_path, f) for f in raw_file]

####################################################
# ================================================================================
# VAE Latent Encoding Setup
# ================================================================================
# Initialize the Stable Video Diffusion VAE encoder
# This VAE will encode video frames into latent representations that are:
# 1. Much smaller in memory (4x compression in spatial dimensions)
# 2. Semantically meaningful for the diffusion model
# 3. Faster to process during training
vae = AutoencoderKLTemporalDecoder.from_pretrained("/home/disk2/gyj/llm/stable-video-diffusion-img2vid", subfolder="vae").to("cuda")

# ================================================================================
# Main Processing Loop
# ================================================================================
failed_num = 0
success_num = 0

for file_num, file_name in enumerate(raw_file):
    # Generate unique annotation index for each trajectory
    # anno_ind_all = int(file_name.split('.')[-2].split('_')[-1])
    anno_ind_all = file_num
    
    # Split data: every 50th trajectory goes to validation set
    data_type = 'val' if anno_ind_all%50==4 else 'train'
    
    # ================================================================================
    # Load Raw Trajectory Data
    # ================================================================================
    with h5py.File(file_name, 'r') as file:
        # img = file['observations']['images']['cam_high'][:]
        arm_qpos, hand_qpos, arm_end_pose, waist_qpos, neck_qpos, action_all, image_dict,texts  = load_hdf5(file_name)
        print(file_name)
        # print(arm_qpos.shape, hand_qpos.shape, arm_end_pose.shape, action.shape, len(image_dict), image_dict.keys(), texts[1])
    
    # ================================================================================
    # Text Preprocessing
    # ================================================================================
    # Extract and clean the text instruction
    text = str(texts[0])[2:-1]

    # Object name standardization for consistency
    # This ensures that similar objects have consistent naming across the dataset
    if 'capybara' in text:
        text = text.replace('capybara', 'pink capybara')
    if 'cube' in text:
        text = text.replace('cube', 'orange cube')
    if 'duck' in text:
        text = text.replace('duck', 'yellow duck')
    if 'mouse' in text:
        text = text.replace('mouse', 'brown mouse')
    if 'seal' in text:
        text = text.replace('seal', 'white seal')
    if 'bamboo' in text:
        p = random.random()
        if p < 0.5:
            text = text.replace('bamboo', 'green bamboo')
    
    # Override with specific task instruction (can be customized)
    text = 'place white bag in left and black bag in right'

    # ================================================================================
    # Temporal Downsampling Configuration
    # ================================================================================
    # Split 1 trajectory into multiple subsequences if data is recorded at high frequency
    # Since the video model predicts 16 frames with frame interval=0.1s,
    # we need to downsample from the original recording frequency
    skip_step = 5  # Take every 5th frame (50Hz -> 10Hz)

    # ================================================================================
    # State Representation Construction
    # ================================================================================
    # For dual-arm + dexterous hand robot:
    # Concatenate: [right_arm, right_hand, left_arm, left_hand]
    # Note: observations are ordered as right-then-left
    assert arm_end_pose.shape[-1] == 14  # 7 DOF per arm (2 arms)
    assert hand_qpos.shape[-1] == 24      # 12 DOF per hand (2 hands)
    
    # Construct state vector: [right_arm(7), right_hand(12), left_arm(7), left_hand(12)]
    states_all = np.concatenate((arm_end_pose[:,:7],      # Right arm pose
                                hand_qpos[:,:12],         # Right hand joints
                                arm_end_pose[:,7:],       # Left arm pose
                                hand_qpos[:,12:]),        # Left hand joints
                               axis=1)

    # Number of trajectory variants to generate (1 for validation, can be more for training)
    num_traj = 1 if data_type == 'val' else 1
    
    for j in range(num_traj):
        # ================================================================================
        # Camera Configuration
        # ================================================================================
        # Define camera order for consistent processing
        key_in_order = ['cam_high', 'cam_left', 'cam_right']  # All available cameras
        latent_key = ['cam_high', 'cam_left', 'cam_right']    # Cameras to encode to latent
        
        # Apply temporal downsampling to actions and states
        action = action_all[j:]
        action = action[::skip_step]

        states = states_all[j:]
        states = states[::skip_step]
        
        # Generate unique trajectory ID
        # idx = k*5+j
        anno_ind = skip_step*anno_ind_all+j
        
        # ================================================================================
        # Multi-Camera Video Processing
        # ================================================================================
        for idx,cam_name in enumerate(key_in_order):
            img_all = image_dict[cam_name]

            # ================================================================================
            # Image Preprocessing: Aspect Ratio Correction
            # ================================================================================
            # Add padding to make images square (required for video models)
            frame, h, w, c = img_all.shape
            pad_h = int(w*0.75)  # Calculate target height for better aspect ratio
            img_pad = np.zeros((frame, pad_h, w, c), dtype=np.uint8)
            
            # Center the original image in the padded frame
            img_pad[:, int(pad_h/2-h/2):int(pad_h/2+h/2), :w, :] = img_all
            img_all = img_pad

            # Apply temporal downsampling to video
            img = img_all[j:]
            img = img[::skip_step]

            # Convert to tensor format for processing
            frames = np.array(img)
            
            # ================================================================================
            # Video Latent Encoding
            # ================================================================================
            # Save latent video representations (encoded through VAE)
            latent_video_path = f"{dir}/latent_videos/{data_type}/{anno_ind}"
            os.makedirs(latent_video_path, exist_ok=True)
            
            # Normalize to [-1, 1] range (required for VAE)
            frames = torch.tensor(frames).permute(0, 3, 1, 2).float().to("cuda") / 255.0*2-1
            
            # Resize to standard 256x256 resolution
            x = torch.nn.functional.interpolate(frames, size=(256, 256), mode='bilinear', align_corners=False)
            
            # Convert back to [0, 255] for video saving
            resize_video = ((x / 2.0 + 0.5).clamp(0, 1)*255)
            resize_video = resize_video.permute(0, 2, 3, 1).cpu().numpy().astype(np.uint8)
            
            # ================================================================================
            # Save Original Video Files
            # ================================================================================
            # Save processed videos as MP4 files for visualization and debugging
            video_path = f"{dir}/videos/{data_type}/{anno_ind}"
            os.makedirs(video_path, exist_ok=True)
            mediapy.write_video(f"{dir}/videos/{data_type}/{anno_ind}/{idx}.mp4", resize_video, fps=10)

            img_path = f"{dir}/imgs/{data_type}/{anno_ind}/{idx}.mp4"

            # ================================================================================
            # VAE Latent Encoding (Memory-Efficient Batched Processing)
            # ================================================================================
            if cam_name in latent_key:
                with torch.no_grad():
                    batch_size = 64  # Process in batches to avoid OOM
                    latents = []
                    
                    # Process video in batches through VAE encoder
                    for i in range(0, len(x), batch_size):
                        batch = x[i:i+batch_size]
                        # Encode batch to latent space and apply scaling factor
                        latent = vae.encode(batch).latent_dist.sample().mul_(vae.config.scaling_factor).cpu()
                        # x = vae.encode(x).latent_dist.sample().mul_(vae.config.scaling_factor).cpu()
                        latents.append(latent)
                    
                    # Concatenate all batches
                    x = torch.cat(latents, dim=0)
                
                # Save latent representation as PyTorch tensor
                torch.save(x, f"{latent_video_path}/{idx}.pt")
        
        success_num += 1

        # print("text", "success!!!",anno_ind_all,"failed_num", failed_num, "success_num", success_num, action.shape)
        print("text", text, "num", file_num, "total_num", len(raw_file))
        
        # ================================================================================
        # Create Annotation JSON File
        # ================================================================================
        # Generate metadata file that describes the trajectory and links to all data files
        # This follows the VPP dataset format specification
        info = {
            "task": "robot_trajectory_prediction",
            "texts": [
                text  # Task instruction
            ],
            # Links to video files for each camera
            "videos": [
                {
                    "video_path": f"videos/{data_type}/{anno_ind}/0.mp4"
                },
                {
                    "video_path": f"videos/{data_type}/{anno_ind}/1.mp4"
                },
                {
                    "video_path": f"videos/{data_type}/{anno_ind}/2.mp4"
                }
            ],
            "episode_id": anno_ind,          # Unique trajectory identifier
            "video_length": len(action),     # Number of timesteps
            # Links to latent video files for each camera
            "latent_videos": [
                {
                    "latent_video_path": f"latent_videos/{data_type}/{anno_ind}/0.pt"
                },
                {
                    "latent_video_path": f"latent_videos/{data_type}/{anno_ind}/1.pt"
                },
                {
                    "latent_video_path": f"latent_videos/{data_type}/{anno_ind}/2.pt"
                },
                
            ],
            "states": states.tolist(),       # Robot proprioceptive state sequence
            "actions": action.tolist(),      # Robot action sequence
            }
        
        # Save annotation file
        # write json file to /localssd/gyj/robo_datasets/opensource_robotdata/sthv2/annotation/train
        os.makedirs(f"{dir}/annotation/{data_type}", exist_ok=True)
        with open(f"{dir}/annotation/{data_type}/{anno_ind}.json", "w") as f:
            json.dump(info, f, indent=2)  


# ================================================================================
# Usage Instructions
# ================================================================================
# Running command:
# CUDA_VISIBLE_DEVICES=2 python step1_prepare_latent_data.py
# 
# This script should be run before training the video model to:
# 1. Convert raw robot data into VPP-compatible format
# 2. Pre-encode videos into latent space to save memory during training
# 3. Create proper train/validation splits
# 4. Generate annotation files with all necessary metadata
#
# Key outputs:
# - videos/{train,val}/*/: MP4 video files for visualization
# - latent_videos/{train,val}/*/: VAE-encoded latent tensors for training
# - annotation/{train,val}/: JSON metadata files
# ================================================================================
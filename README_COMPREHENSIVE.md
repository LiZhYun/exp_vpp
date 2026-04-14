# Comprehensive Guide to Video Prediction Policy (VPP) Repository

## Table of Contents
1. [Overview](#overview)
2. [Architecture Deep Dive](#architecture-deep-dive)
3. [Repository Structure](#repository-structure)
4. [Key Components](#key-components)
5. [Training Workflow](#training-workflow)
6. [Dataset Structure](#dataset-structure)
7. [Implementation Guide](#implementation-guide)
8. [Custom Environment Training](#custom-environment-training)
9. [Technical Details](#technical-details)
10. [Troubleshooting](#troubleshooting)

## Overview

Video Prediction Policy (VPP) is a generalist robot policy framework that leverages predictive visual representations for robotic control. It combines:

1. **Video Prediction Models**: Fine-tuned Stable Video Diffusion (SVD) models that predict future video frames
2. **Action Prediction Models**: Diffusion Transformer policies that learn inverse dynamics conditioned on video predictions

The key innovation is using the internal representations of video prediction models as rich visual features for action prediction, enabling better generalization across tasks.

## Architecture Deep Dive

### Overall Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        VPP Pipeline                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Stage 1: Video Prediction Model                             │
│  ┌────────────────┐    ┌─────────────┐   ┌──────────────┐  │
│  │ RGB Observations│ -> │ SVD Encoder │-> │ Latent Space │  │
│  └────────────────┘    └─────────────┘   └──────────────┘  │
│                              │                     │          │
│                              v                     v          │
│                    ┌──────────────────┐  ┌──────────────┐   │
│                    │ Text Conditioning │  │ SVD Decoder  │   │
│                    └──────────────────┘  └──────────────┘   │
│                                                    │          │
│                                                    v          │
│                                          ┌──────────────────┐│
│                                          │ Predicted Video  ││
│                                          └──────────────────┘│
│                                                              │
│  Stage 2: Action Prediction                                  │
│  ┌─────────────────┐    ┌──────────────────┐               │
│  │ Video Features  │ -> │ Video Transformer │               │
│  │ (from SVD)      │    │ (2D/3D)          │               │
│  └─────────────────┘    └──────────────────┘               │
│           │                       │                          │
│           v                       v                          │
│  ┌─────────────────┐    ┌──────────────────┐               │
│  │ Language Goal   │ -> │ Diffusion Policy │               │
│  │ Encoder (CLIP)  │    │ (EDM-based)     │               │
│  └─────────────────┘    └──────────────────┘               │
│                                   │                          │
│                                   v                          │
│                          ┌──────────────────┐               │
│                          │ Action Sequence  │               │
│                          └──────────────────┘               │
└─────────────────────────────────────────────────────────────┘
```

### Component Details

#### 1. Video Prediction Model (SVD-based)
- **Base Model**: Stable Video Diffusion (SVD)
- **Modifications**: 
  - Added text conditioning via CLIP embeddings
  - Fine-tuned on robot manipulation datasets
  - Supports multi-camera input
  - Extracts intermediate features for action prediction

#### 2. Feature Extraction
- **Diffusion Feature Extractor**: Extracts features from specific layers of the U-Net
- **Layer Selection**: Can use single layer or multiple layers (controlled by `use_all_layer`)
- **Feature Dimensions**: Varies by layer (1280, 1280, 1280, 640)

#### 3. Video Transformer
- **2D Version**: Processes spatial features independently
- **3D Version**: Includes temporal attention for better motion understanding
- **Architecture**:
  ```python
  Video_Former_3D(
    dim=latent_dim,          # Feature dimension (384)
    depth=Former_depth,      # Number of transformer layers (6)
    heads=Former_heads,      # Number of attention heads (8)
    num_latents=num_latents, # Number of latent tokens (224)
    condition_dim=condition_dim # Input feature dimension
  )
  ```

#### 4. Diffusion Policy
- **Type**: EDM (Elucidated Diffusion Models) based
- **Denoiser**: GCDenoiser with goal conditioning
- **Sampling**: Supports multiple samplers (DDIM, Euler, Heun, etc.)
- **Action Space**: Continuous actions with configurable dimensions

## Repository Structure

```
video-prediction-policy/
├── calvin/                      # Calvin environment and models
│   ├── calvin_env/             # Environment implementation
│   └── calvin_models/          # Calvin-specific models
│
├── models/                     # Pretrained model storage
│   ├── clip-vit-base-patch32/ # CLIP text encoder
│   ├── svd-robot/             # Fine-tuned SVD model
│   └── dp-calvin/             # Action prediction model
│
├── policy_models/              # Core VPP implementation
│   ├── VPP_policy.py          # Main policy class
│   ├── VPP_policy_xbot.py     # XBot-specific policy
│   ├── datasets/              # Dataset loaders
│   ├── edm_diffusion/         # Diffusion model components
│   ├── module/                # Network modules
│   └── rollout/               # Evaluation rollout code
│
├── video_models/              # Video prediction pipeline
│   └── pipeline.py           # Modified SVD pipeline
│
├── video_dataset/             # Video dataset loaders
│   ├── dataset_mix.py        # Multi-dataset loader
│   └── dataset_mix_v1.py     # Updated version
│
├── policy_conf/               # Policy training configs
│   ├── VPP_Calvinabc_train.yaml
│   └── VPP_xbot_train.yaml
│
├── video_conf/                # Video model configs
│   ├── train_calvin_svd.yaml
│   └── train_svd.yaml
│
├── step1_*.py                 # Stage 1: Video model training
├── step2_*.py                 # Stage 2: Action model training
└── step3_*.py                 # Stage 3: Deployment
```

## Key Components

### 1. Video Model Training (`step1_train_svd.py`)

The video model training involves:
- Loading pretrained SVD model
- Adding text conditioning through CLIP
- Fine-tuning on robot manipulation videos
- Extracting and saving latent representations

Key functions:
```python
def finetune_unet(batch, accelerator, pipeline, unet, tokenizer, text_encoder, image_encoder, args):
    # Main training function
    # 1. Encode videos to latent space
    # 2. Add text conditioning
    # 3. Apply diffusion training with EDM formulation
    # 4. Compute prediction loss
```

### 2. Action Model Training (`step2_train_action_calvin.py`)

The action model training:
- Loads pre-extracted video features
- Trains diffusion policy for action prediction
- Uses multi-step action sequences

Key components:
```python
class VPP_Policy(pl.LightningModule):
    def training_step(self, dataset_batch):
        # 1. Extract predictive features from video model
        predictive_feature, latent_goal = self.extract_predictive_feature(dataset_batch)
        
        # 2. Compute diffusion loss for action prediction
        act_loss, sigmas, noise = self.diffusion_loss(
            predictive_feature,
            latent_goal,
            dataset_batch["actions"]
        )
```

### 3. Dataset Structure (`video_dataset/dataset_mix.py`)

Handles multiple datasets simultaneously:
- **Supported Datasets**: Calvin, Bridge, RT-1, Something-Something V2, XBot, XHand
- **Data Format**:
  ```
  dataset_root/
  ├── annotation/
  │   └── {train,val}/
  │       └── *.json  # Trajectory annotations
  ├── videos/
  │   └── {train,val}/
  │       └── */      # Video files per trajectory
  └── latent_videos/
      └── {train,val}/
          └── */      # Pre-extracted latents
  ```

### 4. Feature Extraction (`policy_models/module/diffusion_extract.py`)

Extracts features from video diffusion model:
```python
class Diffusion_feature_extractor:
    def forward(self, images, texts, timestep, extract_layer_idx):
        # 1. Encode images and text
        # 2. Run partial diffusion forward pass
        # 3. Extract features from specified layer
        # 4. Return features for action prediction
```

## Training Workflow

### Stage 1: Video Model Training

1. **Prepare Latent Data** (`step1_prepare_latent.py`):
   ```bash
   python step1_prepare_latent.py \
     --dataset_dir /path/to/datasets \
     --output_dir /path/to/latents
   ```

2. **Train Video Model**:
   ```bash
   accelerate launch step1_train_svd.py \
     --config video_conf/train_calvin_svd.yaml \
     --pretrained_model_path /path/to/svd-robot
   ```

3. **Key Training Parameters**:
   - `sequence_length`: Number of frames (16)
   - `batch_size`: Training batch size (6)
   - `learning_rate`: 5e-6
   - `max_train_steps`: 500000
   - `checkpointing_steps`: 20000

### Stage 2: Action Model Training

1. **Prepare Annotations** (`step2_prepare_json.py`):
   ```bash
   python step2_prepare_json.py \
     --dataset_dir /path/to/dataset \
     --output_file dataset_stats.json
   ```

2. **Train Action Model**:
   ```bash
   accelerate launch step2_train_action_calvin.py \
     --video_model_path /path/to/video_model \
     --text_encoder_path /path/to/clip \
     --root_data_dir /path/to/calvin
   ```

3. **Key Parameters**:
   - `act_window_size`: Action sequence length (10)
   - `num_sampling_steps`: Diffusion steps (10)
   - `latent_dim`: Feature dimension (384)
   - `Former_num_time_embeds`: Temporal embeddings (16)

### Stage 3: Deployment

Deploy trained model (`step3_deploy_real_xbot.py`):
```python
agent = XbotAgent()
# Process observations
actions = agent.run_3image(image1, image2, image3, text, state)
# Execute actions on robot
```

## Dataset Structure

### Expected Format for Custom Datasets

1. **Annotation JSON** (`annotation/{train,val}/*.json`):
   ```json
   {
     "episode_id": "trajectory_001",
     "video_length": 100,
     "texts": ["pick up the red block"],
     "states": [[...], ...],  // Robot proprioceptive states
     "actions": [[...], ...], // Robot actions
     "videos": {
       "0": {"video_path": "videos/train/trajectory_001/0.mp4"},
       "1": {"video_path": "videos/train/trajectory_001/1.mp4"}
     }
   }
   ```

2. **Video Files**:
   - Multiple camera views per trajectory
   - MP4 format recommended
   - Resolution: 256x256 (will be resized if different)

3. **Latent Files** (after preprocessing):
   - PyTorch tensors saved as `.pt` files
   - Shape: `[num_frames, C, H, W]`
   - Pre-encoded through SVD VAE

## Implementation Guide

### Creating a Custom Policy

1. **Define Dataset Class**:
   ```python
   class CustomDataset(Dataset):
       def __getitem__(self, idx):
           # Load video/latent
           # Load text annotation
           # Load actions/states
           return {
               'video': video_tensor,
               'text': text_string,
               'actions': action_sequence,
               'rgb_obs': {
                   'rgb_static': static_cam,
                   'rgb_gripper': gripper_cam
               }
           }
   ```

2. **Configure Training**:
   ```yaml
   # custom_train.yaml
   dataset: 'custom_dataset'
   dataset_dir: '/path/to/data'
   sequence_length: 16
   action_dim: 7  # Adjust for your robot
   ```

3. **Modify Policy if Needed**:
   ```python
   class CustomVPPPolicy(VPP_Policy):
       def __init__(self, custom_param, **kwargs):
           super().__init__(**kwargs)
           # Add custom components
   ```

### Training on Custom Environment

1. **Prepare Your Data**:
   - Record robot demonstrations with multiple camera views
   - Create annotation files with actions and language descriptions
   - Organize in the expected directory structure

2. **Extract Video Latents**:
   ```bash
   python step1_prepare_latent.py \
     --dataset_dir /your/dataset \
     --dataset_name custom_robot
   ```

3. **Fine-tune Video Model** (Optional but recommended):
   ```bash
   # Modify video_conf/train_svd.yaml
   dataset: 'sthv2+bridge+rt1+custom_robot'
   prob: [0.3, 0.2, 0.2, 0.3]
   
   # Run training
   accelerate launch step1_train_svd.py --config video_conf/train_svd.yaml
   ```

4. **Train Action Model**:
   ```bash
   # Create custom config
   cp policy_conf/VPP_Calvinabc_train.yaml policy_conf/VPP_custom_train.yaml
   # Edit configuration for your setup
   
   # Train
   python step2_train_action_custom.py --config policy_conf/VPP_custom_train.yaml
   ```

## Technical Details

### Diffusion Training

1. **Video Model**: Uses EDM formulation with v-prediction
   - Noise schedule: Exponential
   - Sampling: DDIM by default
   - Conditioning: Cross-attention with CLIP embeddings

2. **Action Model**: Goal-conditioned diffusion
   - Denoising network: Transformer-based
   - Conditioning: Concatenated visual features + language goal
   - Loss: Score matching with sigma weighting

### Multi-Camera Support

The system supports multiple camera views:
- **Static cameras**: Environmental view
- **Gripper cameras**: Close-up manipulation view
- **Feature fusion**: Concatenated after feature extraction

### Action Space

- **Continuous actions**: Default 7-DOF (3D position + 3D rotation + gripper)
- **Action normalization**: Min-max normalization to [-1, 1]
- **Multi-step prediction**: Predicts sequences of 10 actions by default

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce `batch_size` in training config
   - Enable `gradient_checkpointing: True`
   - Reduce `num_latents` or `Former_depth`

2. **Video Loading Errors**:
   ```bash
   # Install video dependencies
   pip install decord opencv-python
   ```

3. **Calvin Environment Issues**:
   ```bash
   # Follow Calvin installation carefully
   cd calvin
   sh install.sh
   # May need to install additional rendering dependencies
   ```

4. **Feature Dimension Mismatch**:
   - Check `extract_layer_idx` matches your video model
   - Ensure `use_all_layer` setting is consistent
   - Verify `condition_dim` calculation

### Performance Optimization

1. **Use Pre-extracted Latents**:
   - Saves GPU memory and training time
   - Run `step1_prepare_latent.py` before training

2. **Mixed Precision Training**:
   ```yaml
   mixed_precision: "fp16"  # or "bf16" on newer GPUs
   ```

3. **Distributed Training**:
   ```bash
   accelerate launch --multi_gpu --num_processes 8 step1_train_svd.py
   ```

## Advanced Features

### 1. Custom Samplers

Add new diffusion samplers in `policy_models/edm_diffusion/gc_sampling.py`:
```python
def sample_custom(model, state, x_t, goal, sigmas, **kwargs):
    # Implement custom sampling algorithm
    pass
```

### 2. Alternative Video Models

Replace SVD with other video models:
1. Implement feature extraction interface
2. Ensure compatible latent dimensions
3. Update pipeline in `video_models/pipeline.py`

### 3. Multi-Task Training

Configure multiple tasks:
```yaml
dataset: 'task1+task2+task3'
prob: [0.4, 0.3, 0.3]  # Sampling probabilities
```

## Conclusion

VPP provides a flexible framework for learning robot policies through video prediction. The key insights are:

1. **Rich Visual Features**: Video prediction models learn useful representations for action prediction
2. **Generalization**: Pre-training on diverse video data improves policy generalization
3. **Modularity**: Separate video and action models allow flexible training strategies

For specific implementation questions or issues, refer to the paper and original codebase documentation. 
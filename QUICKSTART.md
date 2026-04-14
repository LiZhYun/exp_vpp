# VPP Quick Start Guide

This guide will help you get Video Prediction Policy up and running quickly.

## Prerequisites

- CUDA-capable GPU (minimum 24GB VRAM recommended)
- Python 3.10
- Conda/Mamba

## Quick Installation

```bash
# 1. Clone the repository
git clone https://github.com/HYChou0515/video-prediction-policy.git
cd video-prediction-policy

# 2. Create conda environment
conda create -n vpp python=3.10
conda activate vpp

# 3. Install PyTorch (adjust for your CUDA version)
pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118

# 4. Install dependencies
pip install -r requirements.txt

# 5. Install accelerate for distributed training
pip install accelerate
```

## Download Pre-trained Models

```bash
# Create models directory
mkdir -p models

# Download CLIP encoder
git clone https://huggingface.co/openai/clip-vit-base-patch32 models/clip-vit-base-patch32

# Download fine-tuned SVD model
git clone https://huggingface.co/yjguo/svd-robot models/svd-robot

# Download action model (for Calvin evaluation)
git clone https://huggingface.co/yjguo/dp-calvin models/dp-calvin
```

## Quick Test: Video Prediction

Test video prediction on sample data:

```bash
python make_prediction.py \
  --eval \
  --config video_conf/val_svd.yaml \
  --video_model_path models/svd-robot \
  --clip_model_path models/clip-vit-base-patch32 \
  --val_dataset_dir video_dataset_instance/xhand \
  --val_idx 0
```

This will generate a predicted video in the `video_output` folder.

## Training Your Own Model

### Step 1: Prepare Your Dataset

Create the following structure:
```
my_dataset/
├── annotation/
│   ├── train/
│   │   └── trajectory_001.json
│   └── val/
│       └── trajectory_100.json
└── videos/
    ├── train/
    │   └── trajectory_001/
    │       ├── 0.mp4  # Camera 0
    │       └── 1.mp4  # Camera 1
    └── val/
        └── trajectory_100/
            ├── 0.mp4
            └── 1.mp4
```

Example annotation file:
```json
{
  "episode_id": "trajectory_001",
  "video_length": 100,
  "texts": ["pick up the blue block"],
  "states": [[0.1, 0.2, ...], ...],
  "actions": [[0.01, -0.02, ...], ...],
  "videos": {
    "0": {"video_path": "videos/train/trajectory_001/0.mp4"},
    "1": {"video_path": "videos/train/trajectory_001/1.mp4"}
  }
}
```

### Step 2: Extract Video Latents

```bash
python step1_prepare_latent.py \
  --dataset_dir /path/to/my_dataset \
  --output_dir /path/to/my_dataset/latent_videos
```

### Step 3: Fine-tune Video Model (Optional)

```bash
# Edit video_conf/train_svd.yaml
# Add your dataset to the dataset list

accelerate launch step1_train_svd.py \
  --config video_conf/train_svd.yaml \
  --pretrained_model_path models/svd-robot
```

### Step 4: Train Action Model

```bash
# Create custom config
cp policy_conf/VPP_Calvinabc_train.yaml policy_conf/my_robot_train.yaml

# Edit the config file with your settings
# Key parameters to change:
# - root_data_dir: /path/to/my_dataset
# - action_dim: 7  # Your robot's action dimension
# - batch_size: 16  # Adjust based on GPU memory

# Train
accelerate launch step2_train_action_calvin.py \
  --video_model_path models/svd-robot \
  --text_encoder_path models/clip-vit-base-patch32 \
  --root_data_dir /path/to/my_dataset
```

## Evaluation on Calvin (Optional)

If you want to test on Calvin benchmark:

```bash
# Install Calvin environment
cd calvin
sh install.sh
cd ..

# Download Calvin dataset (500GB)
# Follow instructions at https://github.com/mees/calvin

# Run evaluation
python policy_evaluation/calvin_evaluate.py \
  --video_model_path models/svd-robot-calvin \
  --action_model_folder models/dp-calvin \
  --clip_model_path models/clip-vit-base-patch32 \
  --calvin_abc_dir /path/to/calvin/dataset
```

## Common Configuration Options

### Video Model Training (`video_conf/train_svd.yaml`)
```yaml
train_args:
  batch_size: 6          # Reduce if OOM
  sequence_length: 16    # Number of frames
  learning_rate: 5e-6
  max_train_steps: 100000
  checkpointing_steps: 5000
```

### Action Model Training (`policy_conf/VPP_*.yaml`)
```yaml
batch_size: 28         # Total batch size across GPUs
devices: 4             # Number of GPUs
action_dim: 7          # Robot action dimension
act_window_size: 10    # Action sequence length
max_epochs: 50
```

## Tips for Custom Robots

1. **Start Small**: Begin with a small dataset (100-500 trajectories) to verify the pipeline works.

2. **Camera Setup**: 
   - Use at least 2 cameras (static + gripper)
   - Ensure good lighting and minimal motion blur
   - 256x256 resolution is sufficient

3. **Action Space**:
   - Normalize actions to [-1, 1]
   - Use relative actions (deltas) rather than absolute positions
   - Include gripper state in action vector

4. **Language Annotations**:
   - Keep instructions simple and consistent
   - Use the same phrasing for similar tasks
   - One instruction per trajectory is sufficient

## Troubleshooting

### Out of Memory
```yaml
# Reduce these in config:
batch_size: 4
gradient_checkpointing: true
num_latents: 128  # Instead of 224
Former_depth: 3   # Instead of 6
```

### Slow Training
```bash
# Use pre-extracted latents
python step1_prepare_latent.py --dataset_dir /your/data

# Enable mixed precision
mixed_precision: "fp16"
```

### Poor Video Predictions
- Check if your videos are properly normalized
- Ensure sufficient diversity in training data
- Fine-tune the video model on your domain

## Next Steps

- Read the [comprehensive guide](README_COMPREHENSIVE.md) for detailed explanations
- Check example configs in `policy_conf/` and `video_conf/`
- Join the community discussions for help

Happy training! 🤖 
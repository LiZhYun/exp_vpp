# ================================================================================
# step2_train_action_xbot.py - VPP Action Model Training for XBot Robot
# ================================================================================
# This script trains the action prediction component of VPP specifically for XBot robot.
# XBot is a dual-arm robot with dexterous hands, requiring specialized handling:
# 1. Multi-component loss functions (xyz, rotation, hand joints)
# 2. Dual-arm coordination learning
# 3. High-dimensional action spaces (38 DOF total)
# 4. Hierarchical action weighting for different robot components
#
# The training process:
# 1. Loads pre-extracted video features from the fine-tuned SVD model
# 2. Trains a diffusion transformer to predict action sequences
# 3. Uses goal-conditioned learning with language instructions
# 4. Implements weighted loss for different robot components
# ================================================================================

import torch.nn as nn
# import cv2
from torchvision.utils import save_image

import logging
from pathlib import Path
import sys
from typing import List, Union
import os
import wandb
from time import time
# This is for using the locally installed repo clone when using slurm
sys.path.insert(0, Path(__file__).absolute().parents[1].as_posix())
import hydra
from omegaconf import DictConfig, ListConfig, OmegaConf
from accelerate import Accelerator
import torch
from glob import glob
from copy import deepcopy
from collections import OrderedDict

# from pytorch_lightning import Callback, LightningModule, seed_everything, Trainer

# import mdt.models.mdt_agent as models_m
# from mdt.utils.utils import (
#     get_git_commit_hash,
#     get_last_checkpoint,
#     initialize_pretrained_weights,
#     print_system_env_info,
# )

from policy_models.utils.utils import (
    get_git_commit_hash,
    get_last_checkpoint,
    initialize_pretrained_weights,
    print_system_env_info,
)

#from torch.nn.parallel import DistributedDataParallel as DDP

#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Update Exponential Moving Average (EMA) model.
    
    EMA provides a stable version of the model that often performs better
    at inference time. It maintains a running average of model parameters
    that changes slowly, reducing the impact of noisy gradient updates.
    
    Args:
        ema_model: The EMA version of the model
        model: The current training model
        decay: EMA decay rate (higher = more stable, lower = more responsive)
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        name = name.replace("module.", "")
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    
    Useful for freezing parts of the model during training.
    """
    for p in model.parameters():
        p.requires_grad = flag


def create_logger(logging_dir):
    """
    Create a logger that writes to both log file and stdout.
    
    This helps track training progress and debug issues during long training runs.
    """
    logging.basicConfig(
        level=logging.INFO,
        format='[\033[34m%(asctime)s\033[0m] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
    )
    logger = logging.getLogger(__name__)
    return logger



#################################################################################
#                                  Training Loop                                #
#################################################################################


@hydra.main(config_path="./conf", config_name="VPP_xbot_train")
def train(cfg: DictConfig) -> None:
    """
    Main training function for XBot action model.
    
    This function orchestrates the entire training process:
    1. Sets up distributed training with Accelerate
    2. Loads XBot-specific datasets
    3. Initializes the VPP policy model
    4. Trains with multi-component loss weighting
    5. Validates and saves checkpoints
    
    Args:
        cfg: Hydra configuration containing all training parameters
    """
    # ================================================================================
    # Training Setup and Initialization
    # ================================================================================
    os.environ['HYDRA_FULL_ERROR'] = '1'
    accelerator = Accelerator()
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    device = accelerator.device
    
    # Set matrix multiplication precision for better performance on newer GPUs
    torch.set_float32_matmul_precision('medium')
    
    # ================================================================================
    # Logging and Experiment Tracking Setup
    # ================================================================================
    if accelerator.is_main_process:
        # Create experiment directories
        os.makedirs(cfg.log_dir, exist_ok=True)
        from datetime import datetime
        uuid = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        experiment_dir = "icml2025"
        checkpoint_dir = f"{experiment_dir}/checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Initialize logging
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")
        logger.info(f"Training with the following config:\n{OmegaConf.to_yaml(cfg)}")
        logger.info(f"Global batch size {cfg.batch_size} num_processes ({accelerator.num_processes})")
        
        # Initialize Weights & Biases for experiment tracking
        wandb.init(
            project=cfg.benchmark_name,
            name=f"{cfg.uuid}_{uuid}",
        )

    # ================================================================================
    # Dataset Loading - XBot Specific
    # ================================================================================
    # Load XBot-specific datasets that handle dual-arm robot demonstrations
    from policy_models.datasets.real_dataset import Dataset_policy
    from policy_models.datasets.xbot_dataset import Dataset_xbot
    
    dataset_args = cfg.dataset_args
    
    # Training dataset: Contains robot demonstrations with video features and actions
    train_dataset = Dataset_xbot(dataset_args, mode="train")
    test_dataset = Dataset_xbot(dataset_args, mode="val")
    
    # Create data loaders with appropriate batch sizes and workers
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=dataset_args.batch_size,
        shuffle=dataset_args.shuffle,
        num_workers=dataset_args.num_workers,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, 
        batch_size=dataset_args.test_batch_size,
        shuffle=dataset_args.shuffle,
        num_workers=2,
    )

    # ================================================================================
    # Model Initialization
    # ================================================================================
    print("accelerator.device", str(accelerator.device))
    cfg.model.device = str(accelerator.device)
    
    # Instantiate the VPP policy model using Hydra
    model = hydra.utils.instantiate(cfg.model)
    
    # Load pretrained weights if specified
    if "pretrain_chk" in cfg:
        initialize_pretrained_weights(model, cfg)

    # Load from checkpoint if specified
    if cfg.use_ckpt_path:
        state_dict = torch.load(cfg.ckpt_path, map_location='cpu')
        print('load_from_ckpt:', cfg.ckpt_path)
        model.load_state_dict(state_dict['model'])

    # Move model to device and process device-specific components
    model = model.to(accelerator.device)
    model.process_device()  # This moves video models to correct device
    
    if accelerator.is_main_process:
        logger.info(f"DiT Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ================================================================================
    # Optimizer and Scheduler Setup
    # ================================================================================
    # Get optimizer and learning rate scheduler from model configuration
    opt = model.configure_optimizers()["optimizer"]
    Ir_scheduler = model.configure_optimizers()["lr_scheduler"]["scheduler"]

    # Initialize model for training
    model.on_train_start()
    if accelerator.is_main_process:
        logger.info(f"model parameter init")
    
    # EMA (Exponential Moving Average) setup - commented out for this training
    # ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training
    # requires_grad(ema, False)
    # update_ema(ema, model, decay=0)  # Ensure EMA is initialized with synced weights
    # ema.eval()
    
    model.train()

    # ================================================================================
    # Distributed Training Setup
    # ================================================================================
    # Prepare all components for distributed training with Accelerate
    model, opt, loader, test_loader = accelerator.prepare(model, opt, train_loader, test_loader)

    ########################## Start Training !!! ##########################
    
    # ================================================================================
    # Training Loop Variables
    # ================================================================================
    train_steps = 0
    log_steps = 0
    running_loss = 0
    start_time = time()
    eval_batch = None
    best_eval_loss = 1e8

    if accelerator.is_main_process:
        logger.info(f"Training for {cfg.max_epochs} epochs...")

    # Initialize loss tracking for different robot components
    running_loss = 0
    running_loss_xyz, running_loss_rot, running_loss_hand = 0, 0, 0
    
    # ================================================================================
    # Main Training Loop
    # ================================================================================
    for epoch in range(cfg.max_epochs):
        if accelerator.is_main_process:
            logger.info(f"Beginning epoch {epoch}...")
        
        for idx, data_batch in enumerate(loader):
            # Debug limiting for quick testing
            # if idx==50:
            #     break
            
            # ================================================================================
            # Forward Pass with Multi-Component Loss
            # ================================================================================
            with accelerator.autocast():
                # XBot-specific forward pass that returns separate loss components
                # This allows for fine-grained control over different robot parts
                _, loss_xyz, loss_rot, loss_hand = model(data_batch, xbot=True)
            
            opt.zero_grad()
            
            # ================================================================================
            # Multi-Component Loss Weighting for XBot
            # ================================================================================
            # Combine losses with different weights for different robot components:
            # - xyz: Position control (weight=2.0) - Critical for manipulation
            # - rot: Rotation control (weight=2.0) - Important for object orientation
            # - hand: Hand joint control (weight=1.0) - Fine manipulation
            loss = 2*loss_xyz + 2*loss_rot + 1*loss_hand
            
            # Alternative weighting schemes (commented out):
            # loss = loss_xyz*1.5 + loss_rot*1.5 + loss_hand*0.8
            # loss = loss_xyz*1.5 + loss_rot*1.5 + loss_hand*0.4
            
            # ================================================================================
            # Backward Pass and Optimization
            # ================================================================================
            accelerator.backward(loss)
            opt.step()
            Ir_scheduler.step()
            # update_ema(ema, model)  # Update EMA if enabled
            
            # ================================================================================
            # Loss Tracking
            # ================================================================================
            running_loss += loss
            running_loss_xyz += loss_xyz
            running_loss_rot += loss_rot
            running_loss_hand += loss_hand

            log_steps += 1
            train_steps += 1
            
            # ================================================================================
            # Logging and Monitoring
            # ================================================================================
            if train_steps % cfg.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                
                # Calculate average losses over logging interval
                avg_loss = running_loss / cfg.log_every
                avg_loss_xyz = running_loss_xyz / cfg.log_every
                avg_loss_rot = running_loss_rot / cfg.log_every
                avg_loss_hand = running_loss_hand / cfg.log_every

                avg_loss = avg_loss.item()

                if accelerator.is_main_process:
                    # Log detailed component-wise losses
                    logger.info(f"(step={train_steps:07d}) Train total Loss : {avg_loss:.6f},"
                               f"xyz loss:{avg_loss_xyz:.6f},"
                               f"rot loss:{avg_loss_rot:.6f},"
                               f" hand loss:{avg_loss_hand:.6f},"
                               f" Train Steps/Sec: {steps_per_sec:.2f}")
                    
                    # Log to Weights & Biases
                    wandb.log({"train_loss": avg_loss, "step": train_steps})
                    wandb.log({"train_loss_xyz": avg_loss_xyz, "step": train_steps})
                    wandb.log({"train_loss_rot": avg_loss_rot, "step": train_steps})
                    wandb.log({"train_loss_hand": avg_loss_hand, "step": train_steps})
                
                # Reset monitoring variables
                running_loss = 0
                running_loss_xyz, running_loss_rot, running_loss_hand = 0, 0, 0
                log_steps = 0
                start_time = time()
        
        ######################## Evaluate at end of a epoch ########################
        
        # ================================================================================
        # Validation Loop
        # ================================================================================
        val_log_step = 0
        model.eval()
        if accelerator.is_main_process:
            logger.info(f"Finished training epoch {epoch}")
            logger.info(f"started validation epoch {epoch}")
        
        # Initialize validation loss tracking
        total_val_loss = 0
        loss_xyz, loss_rot, loss_hand = 0, 0, 0
        
        for test_batch in test_loader:
            print_it = True if (val_log_step == 0 and accelerator.is_main_process) else False
            
            # Run validation step (handles distributed training properly)
            val_loss = model.module.validation_step_xbot(test_batch, print_it) if accelerator.num_processes > 1 else model.validation_step(test_batch)
            
            # Gather losses from all processes for accurate averaging
            total_val_loss += accelerator.gather_for_metrics(val_loss["validation_loss"]).mean().item()
            loss_xyz += accelerator.gather_for_metrics(val_loss["loss_xyz"]).mean().item()
            loss_rot += accelerator.gather_for_metrics(val_loss["loss_rot"]).mean().item()
            loss_hand += accelerator.gather_for_metrics(val_loss["loss_hand"]).mean().item()
            val_log_step += 1
        
        model.train()

        # ================================================================================
        # Validation Logging and Checkpointing
        # ================================================================================
        if accelerator.is_main_process:
            # Calculate average validation losses
            total_val_loss = total_val_loss / val_log_step
            loss_xyz = loss_xyz / val_log_step
            loss_rot = loss_rot / val_log_step
            loss_hand = loss_hand / val_log_step
            
            # Log validation results
            logger.info(f"Validation Loss: {total_val_loss:.6f}")
            logger.info(f"Validation Loss_xyz: {loss_xyz:.6f}")
            logger.info(f"Validation Loss_rot: {loss_rot:.6f}")
            logger.info(f"Validation Loss_hand: {loss_hand:.6f}")
            
            # Log to Weights & Biases
            wandb.log({"val_loss": total_val_loss, "step": train_steps})
            wandb.log({"val_loss_xyz": loss_xyz, "step": train_steps})
            wandb.log({"val_loss_rot": loss_rot, "step": train_steps})
            wandb.log({"val_loss_hand": loss_hand, "step": train_steps})
        
            # ================================================================================
            # Model Checkpointing
            # ================================================================================
            # Prepare checkpoint data
            checkpoint = {
                "model": model.module.state_dict() if accelerator.num_processes > 1 else model.state_dict(),
                "args": cfg,
            }
            
            # Save checkpoint if validation loss improved or at regular intervals
            if total_val_loss < best_eval_loss or epoch % 20 == 0:
                checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}_{total_val_loss:.6f}.pt"
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")
                best_eval_loss = total_val_loss
            
            # Always save the latest checkpoint
            last_path = f"{checkpoint_dir}/last.pt"
            torch.save(checkpoint, last_path)


if __name__ == "__main__":
    # ================================================================================
    # Environment Setup
    # ================================================================================
    # Configure CUDA and distributed training environment
    # os.environ["PL_TORCH_DISTRIBUTED_BACKEND"] = "gloo"
    
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"       # Enable CUDA error checking
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID" # Consistent GPU ordering
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5"  # Specify GPUs to use
    
    print(torch.cuda.is_available())
    print(torch.cuda.device_count())
    
    # Enable tokenizer parallelism for faster text processing
    os.environ["TOKENIZERS_PARALLELISM"] = 'True'
    
    # Start training
    train()

# ================================================================================
# Usage Examples
# ================================================================================
# Single-GPU training:
# python step2_train_action_xbot.py
#
# Multi-GPU training with Accelerate:
# CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch step2_train_action_xbot.py
#
# Training with specific port (if default port is busy):
# CUDA_VISIBLE_DEVICES=0,1 accelerate launch --main_process_port 29504 step2_train_action_xbot.py
#
# Offline Weights & Biases logging:
# WANDB_MODE=offline CUDA_VISIBLE_DEVICES=4,5,6,7 accelerate launch step2_train_action_xbot.py
# ================================================================================
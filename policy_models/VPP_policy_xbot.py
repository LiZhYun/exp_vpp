# Video Prediction Policy (VPP) for XBot Robot Implementation
# 
# This file implements a video prediction policy specifically designed for the XBot dual-arm robot.
# VPP leverages pre-trained Stable Video Diffusion (SVD) models to extract predictive features
# and trains a diffusion-based action policy for robot manipulation tasks.
#
# === KEY CONCEPTS ===
#
# 1. TWO-STAGE TRAINING APPROACH:
#    Stage 1: Train/fine-tune SVD model on robot videos (step1_train_svd.py)
#    Stage 2: Train action prediction diffusion model using SVD features (this file)
#
# 2. VIDEO PREDICTION FOR ROBOTICS:
#    - Uses SVD's internal representations that encode "what happens next" in videos
#    - These predictive features are rich with temporal dynamics and scene understanding
#    - More powerful than static visual features for action prediction
#
# 3. XBOT-SPECIFIC FEATURES:
#    - Dual-arm robot with 38 DOF total (19 per arm)
#    - Component-wise loss weighting (xyz, rotation, hand joints)
#    - Multi-camera support (static + 2 gripper cameras)
#    - Text-conditioned manipulation via CLIP embeddings
#
# 4. EDM DIFFUSION FORMULATION:
#    - Uses Elucidated Diffusion Models (EDM) for stable training
#    - Predicts denoised actions directly (not noise)
#    - Better convergence than standard DDPM formulation
#
# 5. INFERENCE PIPELINE:
#    - Multi-camera RGB + language instruction → SVD features → Video Former → Diffusion denoising → Robot actions
#    - Generates action sequences (not single actions) for smooth execution
#
# === USAGE ===
# This class is instantiated via Hydra configuration in training scripts.
# See policy_conf/VPP_xbot_train.yaml for parameter configuration.
#
# === REFERENCES ===
# - Stable Video Diffusion: https://arxiv.org/abs/2311.15127
# - EDM: https://arxiv.org/abs/2206.00364
# - VPP approach builds on video prediction for robotic control

import logging
from typing import Dict, Optional, Tuple
from functools import partial

from omegaconf import DictConfig, OmegaConf
import pytorch_lightning as pl
from pytorch_lightning.utilities import rank_zero_only
import einops
from policy_models.edm_diffusion.score_wrappers import GCDenoiser

from policy_models.module.clip_lang_encoder import LangClip
from policy_models.edm_diffusion.gc_sampling import *
from policy_models.utils.lr_schedulers.tri_stage_scheduler import TriStageLRScheduler
from policy_models.module.Video_Former import Video_Former_2D,Video_Former_3D
from diffusers import StableVideoDiffusionPipeline
from policy_models.module.diffusion_extract import Diffusion_feature_extractor
from transformers import AutoTokenizer, CLIPTextModelWithProjection


logger = logging.getLogger(__name__)

def load_primary_models(pretrained_model_path, eval=False):
    """
    Load the pre-trained Stable Video Diffusion (SVD) model pipeline.
    
    Args:
        pretrained_model_path (str): Path to the pre-trained SVD checkpoint
        eval (bool): If True, loads model in float16 for inference; if False, loads in float32 for training
    
    Returns:
        StableVideoDiffusionPipeline: The loaded SVD pipeline with UNet, VAE, and scheduler
    """
    print('load primary models from:', pretrained_model_path)
    if eval:
        # Use float16 for inference to save memory
        pipeline = StableVideoDiffusionPipeline.from_pretrained(pretrained_model_path, torch_dtype=torch.float16)
    else:
        # Use float32 for training to maintain precision
        pipeline = StableVideoDiffusionPipeline.from_pretrained(pretrained_model_path)
    return pipeline


class VPP_Policy(nn.Module):#pl.LightningModule):
    """
    Video Prediction Policy (VPP) for XBot Robot Manipulation
    
    This class implements a two-stage video prediction policy:
    1. Stage 1: Uses pre-trained Stable Video Diffusion (SVD) to extract predictive visual features
    2. Stage 2: Trains a diffusion transformer to predict robot actions from these features
    
    Key Features:
    - Multi-camera support (static + gripper cameras)
    - Text-conditioned goal specification via CLIP embeddings
    - Dual-arm robot support (38 DOF for XBot)
    - Component-wise loss weighting (xyz, rotation, hand joints)
    - EDM (Elucidated Diffusion Models) formulation for stable training
    """

    def __init__(
            self,
            # Optimizer and scheduler configuration
            optimizer: DictConfig,
            lr_scheduler: DictConfig,
            
            # Model architecture parameters
            latent_dim: int = 512,                    # Dimension of the latent feature space
            multistep: int = 10,                      # Number of multistep predictions
            
            # Diffusion sampling parameters
            sampler_type: str = 'ddim',               # Type of diffusion sampler ('ddim', 'heun', etc.)
            num_sampling_steps: int = 10,             # Number of denoising steps during inference
            sigma_data: float = 0.5,                  # Data scaling parameter for EDM formulation
            sigma_min: float = 0.001,                 # Minimum noise level
            sigma_max: float = 80,                    # Maximum noise level
            noise_scheduler: str = 'exponential',     # Noise schedule type
            sigma_sample_density_type: str = 'loglogistic',  # Noise sampling distribution
            
            # Training configuration
            use_lr_scheduler: bool = True,            # Whether to use learning rate scheduling
            act_window_size: int = 10,                # Action sequence length to predict
            use_text_not_embedding: bool = False,     # Use raw text vs pre-computed embeddings
            seed: int = 42,                           # Random seed for reproducibility
            
            # Pre-trained model paths
            pretrained_model_path: str = '/cephfs/shared/gyj/ckpt/svd_pre/checkpoint-100000',  # SVD checkpoint
            text_encoder_path: str = '/cephfs/shared/llm/clip-vit-base-patch32',              # CLIP text encoder
            
            # Video Former (attention mechanism) parameters
            Former_depth: int = 3,                    # Number of transformer layers
            Former_heads: int = 8,                    # Number of attention heads
            Former_dim_head: int = 64,                # Dimension per attention head
            Former_num_time_embeds: int = 1,          # Number of temporal embeddings
            num_latents: int = 3,                     # Number of latent tokens for cross-attention
            use_3d_Former: bool = False,              # Use 3D vs 2D Video Former
            
            # Feature extraction parameters
            timestep: int = 20,                       # Timestep to extract features from SVD UNet
            extract_layer_idx: int = 1,               # Which UNet layer to extract features from (0,1,2)
            use_all_layer: bool = False,              # Whether to use features from all layers
            
            # Robot-specific parameters
            obs_seq_len: int = 1,                     # Length of observation sequence
            action_dim: int = 18,                     # Robot action dimensionality (38 for XBot dual-arm)
            action_seq_len: int = 10,                 # Length of action sequence to predict
            proprio_dim: int = 19,                    # Proprioceptive state dimensionality
            device: str = 'cuda',                     # Device to run on
    ):
        super(VPP_Policy, self).__init__()
        
        # Store core configuration
        self.device = device
        self.dtype = torch.float32
        self.latent_dim = latent_dim
        self.use_all_layer = use_all_layer

        # Action prediction configuration
        self.act_window_size = act_window_size
        self.action_dim = action_dim

        # Feature extraction configuration
        self.timestep = timestep
        self.extract_layer_idx = extract_layer_idx
        self.use_3d_Former = use_3d_Former

        # Define condition dimensions based on which UNet layer we extract from
        # Layer 0: 1280, Layer 1: 1280, Layer 2: 640 feature dimensions
        condition_dim_list = [1280,1280,640]
        condition_dim = condition_dim_list[extract_layer_idx]

        # Initialize Video Former for processing extracted visual features
        # This is the key component that processes SVD features for action prediction
        if use_3d_Former:
            # 3D Former processes spatial-temporal features with temporal attention
            self.Video_Former = Video_Former_3D(
                dim=latent_dim,                       # Output feature dimension
                depth=Former_depth,                   # Number of transformer layers
                dim_head=Former_dim_head,             # Attention head dimension
                heads=Former_heads,                   # Number of attention heads
                num_time_embeds=Former_num_time_embeds,  # Temporal embedding count
                num_latents=num_latents,              # Number of cross-attention tokens
                condition_dim=condition_dim,          # Input feature dimension from SVD
                use_temporal=True,                    # Enable temporal modeling
             )
        else:
            # 2D Former processes features frame-by-frame without temporal modeling
            self.Video_Former = Video_Former_2D(
                    dim=latent_dim,
                    depth=Former_depth,
                    dim_head=Former_dim_head,
                    heads=Former_heads,
                    num_time_embeds=Former_num_time_embeds,
                    num_latents=num_latents,
                    condition_dim=condition_dim,
                 )

        print('use_3d_Former:', self.use_3d_Former)
        print('use_all_layer',self.use_all_layer)

        self.seed = seed
        self.use_lr_scheduler = use_lr_scheduler

        # Load the pre-trained Stable Video Diffusion pipeline
        # This provides the foundational video understanding capabilities
        pipeline = load_primary_models(
            pretrained_model_path , eval = True)

        # Load CLIP text encoder for processing language goals
        # XBot uses text instructions like "pick up the red block"
        text_encoder = CLIPTextModelWithProjection.from_pretrained(text_encoder_path)
        tokenizer = AutoTokenizer.from_pretrained(text_encoder_path, use_fast=False)

        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        text_encoder = text_encoder.to(self.device).eval()

        # Freeze all pre-trained components to preserve learned representations
        # We only train the action prediction head, not the vision backbone
        for param in pipeline.image_encoder.parameters():
            param.requires_grad = False
        for param in text_encoder.parameters():
            param.requires_grad = False
        for param in pipeline.vae.parameters():
            param.requires_grad = False
        for param in pipeline.unet.parameters():
            param.requires_grad = False

        pipeline = pipeline.to(self.device)
        pipeline.unet.eval()

        # Create the feature extractor that wraps SVD for robotics
        # This extracts predictive features from SVD's UNet during forward passes
        self.TVP_encoder = Diffusion_feature_extractor(pipeline=pipeline,
                                                        tokenizer=tokenizer,
                                                        text_encoder=text_encoder, )
        self.TVP_encoder = self.TVP_encoder.to(self.device)
        
        # Initialize the action prediction model using EDM (Elucidated Diffusion Models)
        # This is the core policy network that predicts robot actions
        self.model = GCDenoiser(action_dim = action_dim,           # XBot has 38 DOF (2 arms × 19 DOF each)
                                obs_dim=latent_dim,                # Processed visual feature dimension
                                proprio_dim=proprio_dim,           # Robot proprioceptive state dimension
                                goal_dim=512,                      # CLIP text embedding dimension
                                num_tokens=num_latents,            # Number of visual tokens
                                goal_window_size = 1,              # Goal conditioning window
                                obs_seq_len = obs_seq_len,         # Observation sequence length
                                act_seq_len = action_seq_len,      # Action sequence length to predict
                                device=self.device,
                                sigma_data=0.5).to(self.device)   # EDM data scaling parameter

        # Store optimizer and scheduler configurations
        self.optimizer_config = optimizer
        self.lr_scheduler = lr_scheduler
        
        # Diffusion model parameters for training and inference
        self.sampler_type = sampler_type                           # DDIM, Heun, LMS, etc.
        self.num_sampling_steps = num_sampling_steps               # Denoising steps
        self.noise_scheduler = noise_scheduler                     # Exponential, linear, etc.
        self.sigma_data = sigma_data                               # EDM data scaling
        self.sigma_min = sigma_min                                 # Minimum noise level
        self.sigma_max = sigma_max                                 # Maximum noise level
        self.sigma_sample_density_type = sigma_sample_density_type # Noise sampling distribution
        
        # Runtime state for multi-step rollouts
        self.rollout_step_counter = 0
        self.multistep = multistep
        self.latent_goal = None
        self.plan = None
        self.use_text_not_embedding = use_text_not_embedding
        self.ema_callback_idx = None

        # Freeze embedding layers that we don't want to update during training
        # These preserve the pre-trained representations
        for param in self.model.inner_model.proprio_emb.parameters():
            param.requires_grad = False
        for param in self.model.inner_model.goal_emb.parameters():
            param.requires_grad = False
        self.model.inner_model.pos_emb.requires_grad = False

    def process_device(self):
        """
        Move model components to the appropriate device.
        Called when device assignment needs to be updated.
        """
        self.TVP_encoder.pipeline = self.TVP_encoder.pipeline.to(self.device)
        self.TVP_encoder.text_encoder = self.TVP_encoder.text_encoder.to(self.device)

    def configure_optimizers(self):
        """
        Initialize optimizers and learning rate schedulers based on model configuration.
        Uses different weight decay for transformer vs other components.
        """
        # Set up optimizer groups with different weight decay for transformers
        optim_groups = [
            {"params": self.model.inner_model.parameters(),
             "weight_decay": self.optimizer_config.transformer_weight_decay},
            {"params": self.Video_Former.parameters(), "weight_decay": self.optimizer_config.transformer_weight_decay},
        ]


        optimizer = torch.optim.AdamW(optim_groups, lr=self.optimizer_config.learning_rate,
                                      betas=self.optimizer_config.betas)

        # Optionally initialize the scheduler
        if self.use_lr_scheduler:
            lr_configs = OmegaConf.create(self.lr_scheduler)
            scheduler = TriStageLRScheduler(optimizer, lr_configs)
            lr_scheduler = {
                "scheduler": scheduler,
                "interval": 'step',
                "frequency": 1,
            }
            return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}
        else:
            return optimizer

    def on_before_zero_grad(self, optimizer=None):
        total_grad_norm = 0.0
        total_param_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_grad_norm += p.grad.norm().item() ** 2
            total_param_norm += p.norm().item() ** 2
        total_grad_norm = total_grad_norm ** 0.5
        total_param_norm = total_param_norm ** 0.5

        self.log("train/grad_norm", total_grad_norm, on_step=True, on_epoch=False, sync_dist=True)
        self.log("train/param_norm", total_param_norm, on_step=True, on_epoch=False, sync_dist=True)


    def training_step(self, dataset_batch: Dict[str, Dict],) -> torch.Tensor:  # type: ignore
        """
        Compute and return the training loss for the MDT Agent.
        The training loss consists of the score matching loss of the diffusion model
        and the contrastive loss of the CLIP model for the multimodal encoder.

        Args:
            batch: Dictionary containing the batch data for each modality.
            batch_idx: Index of the batch. used for compatibility with pytorch lightning.
            dataloader_idx: Index of the dataloader. used for compatibility with pytorch lightning.

        Returns:
            loss tensor
        """
        total_loss, action_loss = (
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
        )

        predictive_feature, latent_goal= self.extract_predictive_feature(dataset_batch)

        target, model_output = self.diffusion_loss(
            predictive_feature,
            latent_goal,
            dataset_batch["actions"],
        )
        act_loss = (model_output - target).pow(2).flatten(1).mean(),

        action_loss += act_loss
        total_loss += act_loss

        total_bs = dataset_batch["actions"].shape[0]

        self._log_training_metrics(action_loss, total_loss, total_bs)
        return total_loss


    @torch.no_grad()
    def validation_step(self, dataset_batch: Dict[str, Dict]) -> Dict[
        str, torch.Tensor]:  # type: ignore
        """
        Compute and log the validation losses and additional metrics.
        During the validation step, the diffusion model predicts the next action sequence given the current state

        Args:
            batch: Dictionary containing the batch data for each modality.
            batch_idx: Index of the batch. used for compatibility with pytorch lightning.
            dataloader_idx: Index of the dataloader. used for compatibility with pytorch lightning.

        Returns:
            Dictionary containing the sampled plans of plan recognition and plan proposal module, as well as the
            episode indices.
        """
        output = {}
        val_total_act_loss_pp = torch.tensor(0.0).to(self.device)
            # Compute the required embeddings
        predictive_feature, latent_goal= self.extract_predictive_feature(dataset_batch)

        # predict the next action sequence
        action_pred = self.denoise_actions(
            torch.zeros_like(latent_goal).to(latent_goal.device),
            predictive_feature,
            latent_goal,
            inference=True,
        )
        dataset_batch["actions"] = dataset_batch["actions"].to(action_pred.device)
        # compute the mse action loss
        pred_loss = torch.nn.functional.mse_loss(action_pred, dataset_batch["actions"])
        val_total_act_loss_pp += pred_loss

        output[f"idx:"] = dataset_batch["idx"]
        output["validation_loss"] = val_total_act_loss_pp
        return output

    def training_step_xbot(self, dataset_batch: Dict[str, Dict],):
        """
        XBot-specific training step with component-wise loss weighting.
        
        XBot is a dual-arm robot with 38 DOF total:
        - Left arm: 19 DOF (xyz:0-2, rot:3-6, hand:7-18)  
        - Right arm: 19 DOF (xyz:19-21, rot:22-25, hand:26-37)
        
        This method computes weighted losses for each component to balance learning
        across different action modalities (translation, rotation, hand joints).
        
        Args:
            dataset_batch: Batch containing observations, actions, and language goals
            
        Returns:
            tuple: (total_loss, xyz_loss, rotation_loss, hand_loss)
        """
        # Initialize loss components
        total_loss, action_loss, loss_xyz, loss_rot, loss_hand = (
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
        )
        
        # Extract predictive features from video and encode language goal
        predictive_feature, latent_goal= self.extract_predictive_feature(dataset_batch)

        # Compute diffusion loss using EDM formulation
        # Returns both target (ground truth + noise) and model output (denoised prediction)
        target, model_output = self.diffusion_loss(
            predictive_feature,
            latent_goal,
            dataset_batch["actions"],
        )
        
        # Component-wise loss computation for XBot dual-arm robot
        loss_dict = {}
        
        # XYZ translation loss for both arms (6 DOF total)
        # Left arm xyz: 0-2, Right arm xyz: 19-21, weighted by 3/38 each
        loss_dict['loss_xyz'] = (model_output[:,:,:3] - target[:,:,:3]).pow(2).mean()*3/38+(model_output[:,:,19:22] - target[:,:,19:22]).pow(2).mean()*3/38
        
        # Rotation loss for both arms (8 DOF total) 
        # Left arm rot: 3-6, Right arm rot: 22-25, weighted by 4/38 each
        loss_dict['loss_rot'] = (model_output[:,:,3:7] - target[:,:,3:7]).pow(2).mean()*4/38+(model_output[:,:,22:26] - target[:,:,22:26]).pow(2).mean()*4/38
        
        # Hand joint loss for both arms (24 DOF total)
        # Left arm hand: 7-18, Right arm hand: 26-37, weighted by 12/38 each  
        loss_dict['loss_hand'] = (model_output[:,:,7:19] - target[:,:,7:19]).pow(2).mean()*12/38+(model_output[:,:,26:38] - target[:,:,26:38]).pow(2).mean()*12/38

        # Combine all loss components with equal weighting
        act_loss = loss_dict['loss_xyz']+loss_dict['loss_rot']+loss_dict['loss_hand']
        loss_dict['loss'] = act_loss

        # Accumulate losses for logging
        action_loss += act_loss
        loss_xyz += loss_dict['loss_xyz']
        loss_rot += loss_dict['loss_rot']
        loss_hand += loss_dict['loss_hand']
        total_loss += act_loss

        return total_loss, loss_xyz, loss_rot, loss_hand

    @torch.no_grad()
    def validation_step_xbot(self, dataset_batch: Dict[str, Dict], print_it=False) -> Dict[
        str, torch.Tensor]:  # type: ignore
        output = {}
        val_total_act_loss_pp = torch.tensor(0.0).to(self.device)
            # Compute the required embeddings
        # perceptual_emb, latent_goal, image_latent_goal = self.compute_input_embeddings(dataset_batch)
        predictive_feature, latent_goal= self.extract_predictive_feature(dataset_batch)

        # predict the next action sequence
        action_pred = self.denoise_actions(
            torch.zeros_like(latent_goal).to(latent_goal.device),
            predictive_feature,
            latent_goal,
            inference=True,
        )
        dataset_batch["actions"] = dataset_batch["actions"].to(action_pred.device) #(batch, time, dim)
        # loss_xyz  = torch.nn.functional.mse_loss(action_pred[:, :, :3], dataset_batch["actions"][:, :, :3])*3/18
        # loss_rot = torch.nn.functional.mse_loss(action_pred[:, :, 3:-12], dataset_batch["actions"][:, :, 3:-12])*3/18
        # loss_hand = torch.nn.functional.mse_loss(action_pred[:, :, -12:], dataset_batch["actions"][:, :, -12:])*12/18
        model_output = action_pred
        target  = dataset_batch["actions"]
        loss_xyz = (model_output[:,:,:3] - target[:,:,:3]).pow(2).mean()*3/38+(model_output[:,:,19:22] - target[:,:,19:22]).pow(2).mean()*3/38
        loss_rot = (model_output[:,:,3:7] - target[:,:,3:7]).pow(2).mean()*4/38+(model_output[:,:,22:26] - target[:,:,22:26]).pow(2).mean()*4/38
        loss_hand = (model_output[:,:,7:19] - target[:,:,7:19]).pow(2).mean()*12/38+(model_output[:,:,26:38] - target[:,:,26:38]).pow(2).mean()*12/38
        pred_loss = loss_xyz + loss_rot + loss_hand

        # pred_loss = torch.nn.functional.mse_loss(action_pred, dataset_batch["actions"])
        # loss_xyz, loss_rot, loss_hand = 0, 0, 0

        latent_encoder_emb = self.model.inner_model.latent_encoder_emb
        val_total_act_loss_pp += pred_loss


        # output[f"idx_{self.modality_scope}"] = dataset_batch["idx"]
        output["validation_loss"] = val_total_act_loss_pp
        output["loss_xyz"] = loss_xyz
        output["loss_rot"] = loss_rot
        output["loss_hand"] = loss_hand

        if print_it:
            # print(dataset_batch['frame_ids'])
            # print(dataset_batch['ann_file'])
            # print("action_pred_shape:", action_pred.shape)
            frame_ids = [idx.cpu().numpy() for idx in dataset_batch['frame_ids']]
            frame_ids = np.array(frame_ids)
            # print("frame_ids:", frame_ids)
            for i in range(action_pred.shape[0]):
                print('data info', dataset_batch['ann_file'][i], frame_ids[:,i])
                # print("true_action:", dataset_batch["actions"][i].flatten()[:19])
                # print("pred_action:", action_pred[i].flatten()[:19])
                print("true_action:", dataset_batch["actions"][i][:4, :7].flatten())
                print("pred_action:", action_pred[i][:4, :7].flatten())

                print("true_hand:", dataset_batch["actions"][i][:1, -12:].flatten())
                print("pred_hand:", action_pred[i][:1, -12:].flatten())
                print('-----------------------------------------------')
        return output

    def training_step_xhand(self, dataset_batch: Dict[str, Dict],):
        total_loss, action_loss, loss_xyz, loss_rot, loss_hand = (
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
            torch.tensor(0.0).to(self.device),
        )
        predictive_feature, latent_goal= self.extract_predictive_feature(dataset_batch)

        target, model_output = self.diffusion_loss(
            predictive_feature,
            latent_goal,
            dataset_batch["actions"],
        )
        loss_dict = {}
        loss_dict['loss_xyz'] = (model_output[:,:,:3] - target[:,:,:3]).pow(2).mean()*3/18
        loss_dict['loss_rot'] = (model_output[:,:,3:-12] - target[:,:,3:-12]).pow(2).mean()*3/18
        loss_dict['loss_hand'] = (model_output[:,:,-12:] - target[:,:,-12:]).pow(2).mean()*12/18
        act_loss = loss_dict['loss_xyz']+loss_dict['loss_rot']+loss_dict['loss_hand']
        loss_dict['loss'] = act_loss

        action_loss += act_loss
        loss_xyz += loss_dict['loss_xyz']
        loss_rot += loss_dict['loss_rot']
        loss_hand += loss_dict['loss_hand']

        total_loss += act_loss

        return total_loss, loss_xyz, loss_rot, loss_hand

    @torch.no_grad()
    def validation_step_xhand(self, dataset_batch: Dict[str, Dict], print_it=False) -> Dict[
        str, torch.Tensor]:  # type: ignore
        """
        Compute and log the validation losses and additional metrics.
        During the validation step, the diffusion model predicts the next action sequence given the current state

        Args:
            batch: Dictionary containing the batch data for each modality.
            batch_idx: Index of the batch. used for compatibility with pytorch lightning.
            dataloader_idx: Index of the dataloader. used for compatibility with pytorch lightning.

        Returns:
            Dictionary containing the sampled plans of plan recognition and plan proposal networks, as well as the
            episode indices.
        """
        output = {}
        val_total_act_loss_pp = torch.tensor(0.0).to(self.device)
            # Compute the required embeddings
        # perceptual_emb, latent_goal, image_latent_goal = self.compute_input_embeddings(dataset_batch)
        predictive_feature, latent_goal= self.extract_predictive_feature(dataset_batch)

        # predict the next action sequence
        action_pred = self.denoise_actions(
            torch.zeros_like(latent_goal).to(latent_goal.device),
            predictive_feature,
            latent_goal,
            inference=True,
        )
        dataset_batch["actions"] = dataset_batch["actions"].to(action_pred.device) #(batch, time, dim)
        # print("action_pred_shape:", action_pred.shape)
        # print("action_truth_shape:", dataset_batch["actions"].shape)
        
        # compute the mse action loss
        loss_xyz  = torch.nn.functional.mse_loss(action_pred[:, :, :3], dataset_batch["actions"][:, :, :3])*3/18
        loss_rot = torch.nn.functional.mse_loss(action_pred[:, :, 3:-12], dataset_batch["actions"][:, :, 3:-12])*3/18
        loss_hand = torch.nn.functional.mse_loss(action_pred[:, :, -12:], dataset_batch["actions"][:, :, -12:])*12/18
        pred_loss = loss_xyz + loss_rot + loss_hand

        # pred_loss = torch.nn.functional.mse_loss(action_pred, dataset_batch["actions"])
        # loss_xyz, loss_rot, loss_hand = 0, 0, 0

        latent_encoder_emb = self.model.inner_model.latent_encoder_emb
        val_total_act_loss_pp += pred_loss


        # output[f"idx_{self.modality_scope}"] = dataset_batch["idx"]
        output["validation_loss"] = val_total_act_loss_pp
        output["loss_xyz"] = loss_xyz
        output["loss_rot"] = loss_rot
        output["loss_hand"] = loss_hand

        if print_it:
            # print(dataset_batch['frame_ids'])
            # print(dataset_batch['ann_file'])
            # print("action_pred_shape:", action_pred.shape)
            frame_ids = [idx.cpu().numpy() for idx in dataset_batch['frame_ids']]
            frame_ids = np.array(frame_ids)
            # print("frame_ids:", frame_ids)
            for i in range(action_pred.shape[0]):
                print('data info', dataset_batch['ann_file'][i], frame_ids[:,i])
                # print("true_action:", dataset_batch["actions"][i].flatten()[:19])
                # print("pred_action:", action_pred[i].flatten()[:19])
                print("true_action:", dataset_batch["actions"][i][:4, :-12].flatten())
                print("pred_action:", action_pred[i][:4, :-12].flatten())

                print("true_hand:", dataset_batch["actions"][i][:1, -12:].flatten())
                print("pred_hand:", action_pred[i][:1, -12:].flatten())
                print('-----------------------------------------------')
        return output

    def extract_predictive_feature(self, dataset_batch):
        """
        Extract predictive visual features and language goal embeddings.
        
        This is the core method that implements the VPP approach:
        1. Extract multi-camera RGB observations (static + gripper views)
        2. Encode language instructions using CLIP text encoder
        3. Pass images and text through pre-trained SVD model to extract predictive features
        4. Process features through Video Former for action prediction
        
        Args:
            dataset_batch: Dictionary containing RGB observations and language instructions
            
        Returns:
            tuple: (predictive_feature_dict, latent_goal_embedding)
        """
        # 1. Extract multi-camera visual observations
        # Static camera provides third-person view of the scene
        rgb_static = dataset_batch["rgb_obs"]['rgb_static'].to(self.device)
        # Gripper camera provides first-person view from robot's perspective  
        rgb_gripper = dataset_batch["rgb_obs"]['rgb_gripper'].to(self.device)
        # Optional second gripper camera for dual-arm robots like XBot
        if 'rgb_gripper2' in dataset_batch["rgb_obs"]:
            rgb_gripper2 = dataset_batch["rgb_obs"]['rgb_gripper2'].to(self.device)
            
        # 2. Process language instructions for goal conditioning
        modality = "lang"

        assert self.use_text_not_embedding == True
        if self.use_text_not_embedding:
            # Tokenize and encode text instructions using CLIP
            # Example: "pick up the red block and place it in the blue bowl"
            inputs = self.tokenizer(text=dataset_batch["lang_text"], padding='max_length', return_tensors="pt",truncation=True).to(self.text_encoder.device)
            outputs = self.text_encoder(**inputs)
            latent_goal = outputs.text_embeds  # Shape: [batch, 512] CLIP embeddings

        language = dataset_batch["lang_text"]
        batch = rgb_static.shape[0]

        # 3. Extract predictive features using the Video Prediction approach
        if 'rgb_gripper2' not in dataset_batch["rgb_obs"]:
            # Standard dual-camera setup (static + gripper)
            with torch.no_grad():
                # Concatenate cameras for batch processing through SVD
                input_rgb = torch.cat([rgb_static, rgb_gripper], dim=0)  # [2*batch, frames, C, H, W]
                # Duplicate language instructions for each camera view
                language = language + language
                
                # Extract features from SVD UNet at specified timestep and layer
                # This is where the "video prediction" magic happens - we get features
                # that encode what the model thinks will happen next in the video
                perceptual_features = self.TVP_encoder(input_rgb, language, self.timestep,
                                                            self.extract_layer_idx)

            # Reshape features from spatial (H,W) to sequence format
            perceptual_features = einops.rearrange(perceptual_features, 'b f c h w-> b f c (h w)')  # Flatten spatial dims
            perceptual_features = einops.rearrange(perceptual_features, 'b f c l-> b f l c')        # [batch, frames, tokens, channels]

            # Split features back to individual cameras and concatenate along token dimension
            perceptual_features, gripper_feature = torch.split(perceptual_features, [batch, batch], dim=0)
            perceptual_features = torch.cat([perceptual_features, gripper_feature], dim=2)  # Concat tokens from both cameras
        
        else:
            # Triple-camera setup for dual-arm robots (static + 2 grippers)
            with torch.no_grad():
                input_rgb = torch.cat([rgb_static, rgb_gripper, rgb_gripper2], dim=0)  # [3*batch, frames, C, H, W]
                # Triplicate language instructions for three camera views
                language = language + language + language
                
                # Extract features from all three camera views simultaneously
                perceptual_features = self.TVP_encoder(input_rgb, language, self.timestep,
                                                            self.extract_layer_idx)

            # Reshape and split features for three cameras
            perceptual_features = einops.rearrange(perceptual_features, 'b f c h w-> b f c (h w)')
            perceptual_features = einops.rearrange(perceptual_features, 'b f c l-> b f l c')

            # Concatenate tokens from all three camera views
            perceptual_features, gripper_feature1, gripper_feature2 = torch.split(perceptual_features, [batch, batch, batch], dim=0)
            perceptual_features = torch.cat([perceptual_features, gripper_feature1, gripper_feature2], dim=2)

        # 4. Process extracted features through Video Former 
        # This transforms raw SVD features into representations suitable for action prediction
        perceptual_features = perceptual_features.to(torch.float32)
        perceptual_features = self.Video_Former(perceptual_features)  # [batch, frames, num_latents, latent_dim]

        # Package results for action prediction model
        predictive_feature = {'state_images': perceptual_features}
        predictive_feature['modality'] = modality
        # Add proprioceptive state if available (joint positions, etc.)
        if 'state_obs' in dataset_batch.keys():
            predictive_feature['state_obs'] = dataset_batch['state_obs'].to(self.device)

        return predictive_feature, latent_goal


    def _log_training_metrics(self, action_loss, total_loss, total_bs):
        """
        Log the training metrics.
        """
        self.log("train/action_loss", action_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=total_bs)
        self.log("train/total_loss", total_loss, on_step=False, on_epoch=True, sync_dist=True, batch_size=total_bs)

    def _log_validation_metrics(self, pred_loss, img_gen_loss, val_total_act_loss_pp):
        """
        Log the validation metrics.
        """
        self.log(
            "val_act/action_loss",
            val_total_act_loss_pp / len(self.trainer.datamodule.modalities),  # type:ignore
            sync_dist=True,
        )
        self.log(f"val_act/img_gen_loss_pp", img_gen_loss, sync_dist=True)

    def diffusion_loss(
            self,
            perceptual_emb: torch.Tensor,
            latent_goal: torch.Tensor,
            actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute EDM (Elucidated Diffusion Models) training loss for action prediction.
        
        This implements the score matching objective used to train diffusion models.
        Instead of predicting noise directly, EDM predicts the denoised data, which
        provides better training stability and convergence properties.
        
        The loss is: L = ||D(x_noisy, sigma) - x_clean||^2
        where D is the denoiser network and x_noisy = x_clean + sigma * noise
        
        Args:
            perceptual_emb: Visual features from SVD [batch, frames, tokens, dim]
            latent_goal: CLIP text embeddings [batch, 512] 
            actions: Ground truth action sequences [batch, seq_len, action_dim]
            
        Returns:
            tuple: (target_actions, predicted_actions) for loss computation
        """
        self.model.train()
        
        # Sample noise levels from the configured distribution (usually log-logistic)
        # Each sample in the batch gets a different noise level for diverse training
        sigmas = self.make_sample_density()(shape=(len(actions),), device=self.device).to(self.device)
        
        # Generate random noise to add to the clean actions
        noise = torch.randn_like(actions).to(self.device)
        
        # Compute EDM loss: model tries to predict clean actions from noisy ones
        # The model learns to denoise across the full range of noise levels
        target, model_output = self.model.loss(perceptual_emb, actions, latent_goal, noise, sigmas)
        
        return target, model_output

    def denoise_actions(  # type: ignore
            self,
            latent_plan: torch.Tensor,
            perceptual_emb: torch.Tensor,
            latent_goal: torch.Tensor,
            inference: Optional[bool] = False,
            extra_args={}
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate robot actions by denoising from pure noise using the trained diffusion model.
        
        This implements the sampling process where we start from Gaussian noise and iteratively
        denoise it using the learned policy to generate coherent action sequences.
        
        Args:
            latent_plan: Not used in this implementation (legacy parameter)
            perceptual_emb: Visual features from SVD [batch, frames, tokens, dim]
            latent_goal: CLIP text embeddings [batch, 512]
            inference: If True, use full sampling steps; if False, use fewer steps for training
            extra_args: Additional sampling parameters
            
        Returns:
            torch.Tensor: Predicted action sequence [batch, act_window_size, action_dim]
        """
        # Use different number of sampling steps for inference vs training
        if inference:
            sampling_steps = self.num_sampling_steps  # Full quality sampling (e.g., 10 steps)
        else:
            sampling_steps = 10  # Faster sampling during training
            
        self.model.eval()
        
        # Ensure goal embedding has proper dimensions for attention mechanisms
        if len(latent_goal.shape) < len(
                perceptual_emb['state_images'].shape if isinstance(perceptual_emb, dict) else perceptual_emb.shape):
            latent_goal = latent_goal.unsqueeze(1)  # Add sequence dimension if needed
            
        input_state = perceptual_emb
        
        # Generate noise schedule for the sampling process
        # This determines how much noise to remove at each step
        sigmas = self.get_noise_schedule(sampling_steps, self.noise_scheduler)

        # Start from pure Gaussian noise
        # Shape: [batch, action_sequence_length, action_dimensions]
        # For XBot: [batch, 8, 38] (8 timesteps, 38 DOF)
        x = torch.randn((len(latent_goal), self.act_window_size, self.action_dim), device=self.device) * self.sigma_max

        # Iteratively denoise to generate actions
        # This is where the magic happens - noise becomes meaningful robot actions
        actions = self.sample_loop(sigmas, x, input_state, latent_goal, latent_plan, self.sampler_type, extra_args)

        return actions

    def make_sample_density(self):
        """
        Generate a sample density function based on the desired type for training the model
        We mostly use log-logistic as it has no additional hyperparameters to tune.
        """
        sd_config = []
        if self.sigma_sample_density_type == 'lognormal':
            loc = self.sigma_sample_density_mean  # if 'mean' in sd_config else sd_config['loc']
            scale = self.sigma_sample_density_std  # if 'std' in sd_config else sd_config['scale']
            return partial(utils.rand_log_normal, loc=loc, scale=scale)

        if self.sigma_sample_density_type == 'loglogistic':
            loc = sd_config['loc'] if 'loc' in sd_config else math.log(self.sigma_data)
            scale = sd_config['scale'] if 'scale' in sd_config else 0.5
            min_value = sd_config['min_value'] if 'min_value' in sd_config else self.sigma_min
            max_value = sd_config['max_value'] if 'max_value' in sd_config else self.sigma_max
            return partial(utils.rand_log_logistic, loc=loc, scale=scale, min_value=min_value, max_value=max_value)

        if self.sigma_sample_density_type == 'loguniform':
            min_value = sd_config['min_value'] if 'min_value' in sd_config else self.sigma_min
            max_value = sd_config['max_value'] if 'max_value' in sd_config else self.sigma_max
            return partial(utils.rand_log_uniform, min_value=min_value, max_value=max_value)

        if self.sigma_sample_density_type == 'uniform':
            return partial(utils.rand_uniform, min_value=self.sigma_min, max_value=self.sigma_max)

        if self.sigma_sample_density_type == 'v-diffusion':
            min_value = self.min_value if 'min_value' in sd_config else self.sigma_min
            max_value = sd_config['max_value'] if 'max_value' in sd_config else self.sigma_max
            return partial(utils.rand_v_diffusion, sigma_data=self.sigma_data, min_value=min_value, max_value=max_value)
        if self.sigma_sample_density_type == 'discrete':
            sigmas = self.get_noise_schedule(self.num_sampling_steps * 1e5, 'exponential')
            return partial(utils.rand_discrete, values=sigmas)
        if self.sigma_sample_density_type == 'split-lognormal':
            loc = sd_config['mean'] if 'mean' in sd_config else sd_config['loc']
            scale_1 = sd_config['std_1'] if 'std_1' in sd_config else sd_config['scale_1']
            scale_2 = sd_config['std_2'] if 'std_2' in sd_config else sd_config['scale_2']
            return partial(utils.rand_split_log_normal, loc=loc, scale_1=scale_1, scale_2=scale_2)
        else:
            raise ValueError('Unknown sample density type')

    def sample_loop(
            self,
            sigmas,
            x_t: torch.Tensor,
            state: torch.Tensor,
            goal: torch.Tensor,
            latent_plan: torch.Tensor,
            sampler_type: str,
            extra_args={},
    ):
        """
        Main method to generate samples depending on the chosen sampler type. DDIM is the default as it works well in all settings.
        """
        s_churn = extra_args['s_churn'] if 's_churn' in extra_args else 0
        s_min = extra_args['s_min'] if 's_min' in extra_args else 0
        use_scaler = extra_args['use_scaler'] if 'use_scaler' in extra_args else False
        keys = ['s_churn', 'keep_last_actions']
        if bool(extra_args):
            reduced_args = {x: extra_args[x] for x in keys}
        else:
            reduced_args = {}
        if use_scaler:
            scaler = self.scaler
        else:
            scaler = None
        # ODE deterministic
        if sampler_type == 'lms':
            x_0 = sample_lms(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True, extra_args=reduced_args)
        # ODE deterministic can be made stochastic by S_churn != 0
        elif sampler_type == 'heun':
            x_0 = sample_heun(self.model, state, x_t, goal, sigmas, scaler=scaler, s_churn=s_churn, s_tmin=s_min,
                              disable=True)
        # ODE deterministic
        elif sampler_type == 'euler':
            x_0 = sample_euler(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        # SDE stochastic
        elif sampler_type == 'ancestral':
            x_0 = sample_dpm_2_ancestral(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
            # SDE stochastic: combines an ODE euler step with an stochastic noise correcting step
        elif sampler_type == 'euler_ancestral':
            x_0 = sample_euler_ancestral(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        # ODE deterministic
        elif sampler_type == 'dpm':
            x_0 = sample_dpm_2(self.model, state, x_t, goal, sigmas, disable=True)
        # ODE deterministic
        elif sampler_type == 'dpm_adaptive':
            x_0 = sample_dpm_adaptive(self.model, state, x_t, goal, sigmas[-2].item(), sigmas[0].item(), disable=True)
        # ODE deterministic
        elif sampler_type == 'dpm_fast':
            x_0 = sample_dpm_fast(self.model, state, x_t, goal, sigmas[-2].item(), sigmas[0].item(), len(sigmas),
                                  disable=True)
        # 2nd order solver
        elif sampler_type == 'dpmpp_2s_ancestral':
            x_0 = sample_dpmpp_2s_ancestral(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        # 2nd order solver
        elif sampler_type == 'dpmpp_2m':
            x_0 = sample_dpmpp_2m(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == 'dpmpp_2m_sde':
            x_0 = sample_dpmpp_sde(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == 'ddim':
            x_0 = sample_ddim(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == 'dpmpp_2s':
            x_0 = sample_dpmpp_2s(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        elif sampler_type == 'dpmpp_2_with_lms':
            x_0 = sample_dpmpp_2_with_lms(self.model, state, x_t, goal, sigmas, scaler=scaler, disable=True)
        else:
            raise ValueError('desired sampler type not found!')
        return x_0

    def get_noise_schedule(self, n_sampling_steps, noise_schedule_type):
        """
        Get the noise schedule for the sampling steps. Describes the distribution over the noise levels from sigma_min to sigma_max.
        """
        if noise_schedule_type == 'karras':
            return get_sigmas_karras(n_sampling_steps, self.sigma_min, self.sigma_max, 7,
                                     self.device)  # rho=7 is the default from EDM karras
        elif noise_schedule_type == 'exponential':
            return get_sigmas_exponential(n_sampling_steps, self.sigma_min, self.sigma_max, self.device)
        elif noise_schedule_type == 'vp':
            return get_sigmas_vp(n_sampling_steps, device=self.device)
        elif noise_schedule_type == 'linear':
            return get_sigmas_linear(n_sampling_steps, self.sigma_min, self.sigma_max, device=self.device)
        elif noise_schedule_type == 'cosine_beta':
            return cosine_beta_schedule(n_sampling_steps, device=self.device)
        elif noise_schedule_type == 've':
            return get_sigmas_ve(n_sampling_steps, self.sigma_min, self.sigma_max, device=self.device)
        elif noise_schedule_type == 'iddpm':
            return get_iddpm_sigmas(n_sampling_steps, self.sigma_min, self.sigma_max, device=self.device)
        raise ValueError('Unknown noise schedule type')

    def reset(self):
        """
        Call this at the beginning of a new rollout when doing inference.
        """
        self.plan = None
        self.latent_goal = None
        self.rollout_step_counter = 0

    def forward(self,batch, xhand=False, xbot=False):
        if xhand:
            return self.training_step_xhand(batch)
        elif xbot:
            return self.training_step_xbot(batch)
        else:
            return self.training_step(batch)
    

    def eval_forward(self, obs, goal, xhand=False, xbot=False):
        """
        Method for doing inference with the model.
        """
        if 'lang_text' in goal:
            assert self.use_text_not_embedding == True
            if self.use_text_not_embedding:
                inputs = self.tokenizer(text=goal["lang_text"], padding='max_length', return_tensors="pt",truncation=True).to(self.text_encoder.device)
                outputs = self.text_encoder(**inputs)
                latent_goal = outputs.text_embeds
            
            # if self.use_text_not_embedding:
            #     # print(goal.keys())
            #     latent_goal = self.language_goal(goal["lang_text"])
            #     latent_goal = latent_goal.to(torch.float32)
            # else:
            #     latent_goal = self.language_goal(goal["lang"]).unsqueeze(0).to(torch.float32).to(
            #         obs["rgb_obs"]['rgb_static'].device)

        rgb_static = obs["rgb_obs"]['rgb_static'].to(self.device)
        rgb_gripper = obs["rgb_obs"]['rgb_gripper'].to(self.device)
        if 'rgb_gripper2' in obs["rgb_obs"]:
            rgb_gripper2 = obs["rgb_obs"]['rgb_gripper2'].to(self.device)

        language = goal["lang_text"]
        batch = rgb_static.shape[0]

        if 'rgb_gripper2' not in obs["rgb_obs"]:
            with torch.no_grad():
                input_rgb = torch.cat([rgb_static, rgb_gripper], dim=0)
                language = [language] + [language]
                print("input_rgb_shape:", input_rgb.shape)
                print("language_shape:", len(language))
                perceptual_features = self.TVP_encoder(input_rgb, language, self.timestep,
                                                            self.extract_layer_idx)
                # perceptual_features = self.TVP_encoder(input_rgb, language, self.timestep,
                #                                                self.extract_layer_idx, all_layer=self.use_all_layer,
                #                                                step_time=1)
            print("perceptual_features_shape:", perceptual_features.shape)
            perceptual_features = einops.rearrange(perceptual_features, 'b f c h w-> b f c (h w)')
            perceptual_features = einops.rearrange(perceptual_features, 'b f c l-> b f l c')

            perceptual_features, gripper_feature = torch.split(perceptual_features, [batch, batch], dim=0)
            perceptual_features = torch.cat([perceptual_features, gripper_feature], dim=2)
        else:
            with torch.no_grad():
                input_rgb = torch.cat([rgb_static, rgb_gripper, rgb_gripper2], dim=0)
                language = [language] + [language] + [language]
                perceptual_features = self.TVP_encoder(input_rgb, language, self.timestep,
                                                            self.extract_layer_idx)

            perceptual_features = einops.rearrange(perceptual_features, 'b f c h w-> b f c (h w)')
            perceptual_features = einops.rearrange(perceptual_features, 'b f c l-> b f l c')

            perceptual_features, gripper_feature1, gripper_feature2 = torch.split(perceptual_features, [batch, batch, batch], dim=0)
            perceptual_features = torch.cat([perceptual_features, gripper_feature1, gripper_feature2], dim=2)

        perceptual_features = perceptual_features.to(torch.float32)
        perceptual_features = self.Video_Former(perceptual_features)

        perceptual_emb = {'state_images': perceptual_features}

        perceptual_emb['modality'] = "lang"

        if 'state_obs' in obs.keys():
            perceptual_emb['state_obs'] = obs['state_obs'].to(self.device)

        act_seq = self.denoise_actions(
            torch.zeros_like(latent_goal).to(latent_goal.device),
            perceptual_emb,
            latent_goal,
            inference=True,
        )
        return act_seq

    def step(self, obs, goal):
        """
        Do one step of inference with the model. THis method handles the action chunking case.
        Our model is trained to predict a sequence of actions.
        We only compute the sequence once every self.multistep steps.

        Args:
            obs (dict): Observation from environment.
            goal (dict): Goal as visual observation or embedded language instruction.

        Returns:
            Predicted action.
        """
        if self.rollout_step_counter % self.multistep == 0:
            pred_action_seq = self.eval_forward(obs, goal)

            self.pred_action_seq = pred_action_seq

        current_action = self.pred_action_seq[0, self.rollout_step_counter]
        if len(current_action.shape) == 2:
            current_action = einops.rearrange(current_action, 'b d -> b 1 d')
        self.rollout_step_counter += 1
        if self.rollout_step_counter == self.multistep:
            self.rollout_step_counter = 0

        return current_action

    def step_real(self, obs, goal):
        """
        Do one step of inference with the model. THis method handles the action chunking case.
        Our model is trained to predict a sequence of actions.
        We only compute the sequence once every self.multistep steps.

        Args:
            obs (dict): Observation from environment.
            goal (dict): Goal as visual observation or embedded language instruction.

        Returns:
            Predicted action.
        """

        pred_action_seq = self.eval_forward(obs, goal)
        self.pred_action_seq = pred_action_seq

        return pred_action_seq

    def on_train_start(self) -> None:

        self.model.to(dtype=self.dtype)

        self.Video_Former.to(dtype=self.dtype)
        self.text_encoder.to(dtype=self.dtype)
        #self.vae.to(dtype=self.dtype)
        self.TVP_encoder.to(dtype=self.dtype)

    @rank_zero_only
    def on_train_epoch_start(self) -> None:
        logger.info(f"Start training epoch {self.current_epoch}")

    @rank_zero_only
    def on_train_epoch_end(self, unused: Optional = None) -> None:  # type: ignore
        logger.info(f"Finished training epoch {self.current_epoch}")

    @rank_zero_only
    def on_validation_epoch_end(self) -> None:
        logger.info(f"Finished validation epoch {self.current_epoch}")


    def on_validation_epoch_start(self) -> None:
        log_rank_0(f"Start validation epoch {self.current_epoch}")

    @rank_zero_only
    def on_train_epoch_start(self) -> None:
        logger.info(f"Start training epoch {self.current_epoch}")

    @rank_zero_only
    def on_train_epoch_end(self, unused: Optional = None) -> None:  # type: ignore
        logger.info(f"Finished training epoch {self.current_epoch}")

    @rank_zero_only
    def on_validation_epoch_end(self) -> None:
        logger.info(f"Finished validation epoch {self.current_epoch}")

    def on_validation_epoch_start(self) -> None:
        log_rank_0(f"Start validation epoch {self.current_epoch}")


@rank_zero_only
def log_rank_0(*args, **kwargs):
    # when using ddp, only log with rank 0 process
    logger.info(*args, **kwargs)
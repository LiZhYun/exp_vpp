# Diffusion Feature Extractor: Extracting Predictive Features from Stable Video Diffusion
#
# This file implements the core feature extraction mechanism for Video Prediction Policy (VPP).
# It leverages pre-trained Stable Video Diffusion (SVD) models to extract rich predictive features
# that encode "what happens next" in robot manipulation videos.
#
# === KEY CONCEPTS ===
#
# 1. PREDICTIVE FEATURE EXTRACTION:
#    - Runs SVD's UNet forward pass up to a specific layer
#    - Extracts intermediate representations that encode temporal dynamics
#    - These features capture what the model "thinks" will happen next in the video
#
# 2. LAYER-SPECIFIC EXTRACTION:
#    - Different UNet layers capture different levels of abstraction
#    - Layer 0: High-level semantic features (1280D)
#    - Layer 1: Mid-level spatial-temporal features (1280D) 
#    - Layer 2: Low-level detailed features (640D)
#
# 3. TEXT-CONDITIONED PROCESSING:
#    - Encodes language instructions using CLIP text encoder
#    - Adds positional embeddings for better temporal understanding
#    - Supports goal-conditioned video prediction
#
# 4. MULTI-CAMERA SUPPORT:
#    - Processes multiple camera views simultaneously
#    - Efficient batch processing of static + gripper cameras
#
# === PIPELINE ===
# Images + Text → VAE Encoding → UNet Forward (Partial) → Layer Features → Video Former → Action Prediction
#
# === USAGE ===
# This extractor is called by VPP_Policy.extract_predictive_feature() to get SVD features
# that are then processed by Video Former for robot action prediction.

from typing import Dict, Optional, Tuple, Union
from diffusers.models import UNetSpatioTemporalConditionModel
from diffusers import TextToVideoSDPipeline, StableVideoDiffusionPipeline
import torch
import torch.nn as nn
from einops import rearrange, repeat
import math
import random
from transformers import AutoTokenizer, CLIPTextModelWithProjection
import numpy as np

class Diffusion_feature_extractor(nn.Module):
    """
    Feature extractor that leverages Stable Video Diffusion for robot manipulation.
    
    This class extracts predictive features from SVD's UNet by running a partial forward pass
    and stopping at a specified layer. The extracted features encode temporal dynamics and
    scene understanding that are crucial for predicting robot actions.
    
    Key Innovation: Instead of using SVD for video generation, we use its internal 
    representations as rich features for action prediction.
    """
    
    def __init__(
        self,
        pipeline=None,                        # Pre-trained SVD pipeline
        tokenizer=None,                       # CLIP tokenizer for text encoding
        text_encoder=None,                    # CLIP text encoder for language conditioning
        position_encoding=True,               # Add positional embeddings to text
    ):
        super().__init__()
        
        # Initialize with pre-trained models or default paths
        self.pipeline = pipeline if pipeline is not None else StableVideoDiffusionPipeline()
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained("/cephfs/shared/llm/clip-vit-base-patch32",use_fast=False)
        self.text_encoder = text_encoder if text_encoder is not None else CLIPTextModelWithProjection.from_pretrained("/cephfs/shared/llm/clip-vit-base-patch32")
        
        # Configuration parameters
        self.num_frames = 16                  # Number of frames to process
        self.position_encoding = position_encoding  # Whether to add positional embeddings

    @torch.no_grad()
    def forward(
            self,
            pixel_values: torch.Tensor,       # Input RGB images [batch, frames, channels, height, width]
            texts,                            # List of text instructions (e.g., ["pick up the red block"])
            timestep: Union[torch.Tensor, float, int],  # Diffusion timestep for feature extraction
            extract_layer_idx: Union[torch.Tensor, float, int],  # Which UNet layer to extract from (0,1,2)
            use_latent = False,               # Whether input is already in latent space
            all_layer = False,                # Extract features from all layers vs single layer
            step_time = 1,                    # How many diffusion steps to run
            max_length = 20,                  # Maximum text sequence length
    ):
        """
        Extract predictive features from Stable Video Diffusion.
        
        This is the main method that implements the VPP approach:
        1. Encode images to latent space using SVD's VAE
        2. Encode text instructions using CLIP
        3. Run SVD's UNet forward pass up to specified layer
        4. Extract features that encode "what happens next"
        
        Args:
            pixel_values: RGB video frames [batch, frames, C, H, W]
            texts: Language instructions for goal conditioning
            timestep: Diffusion timestep (controls feature abstraction level)
            extract_layer_idx: Which UNet layer to extract from (0=high-level, 2=low-level)
            
        Returns:
            torch.Tensor: Extracted features [batch, frames, channels, height, width]
        """
        
        # Get model configuration and setup
        height = self.pipeline.unet.config.sample_size * self.pipeline.vae_scale_factor //3
        width = self.pipeline.unet.config.sample_size * self.pipeline.vae_scale_factor //3
        self.pipeline.vae.eval()
        self.pipeline.image_encoder.eval()
        device = self.pipeline.unet.device
        dtype = self.pipeline.vae.dtype
        vae = self.pipeline.vae

        num_videos_per_prompt=1
        batch_size = pixel_values.shape[0]

        # 1. Prepare images for VAE encoding
        # Reshape from [batch, frames, C, H, W] to [batch*frames, C, H, W] for efficient processing
        pixel_values = rearrange(pixel_values, 'b f c h w-> (b f) c h w').to(dtype)

        # 2. Encode text instructions using CLIP
        # This creates goal-conditioned features that guide the diffusion process
        with torch.no_grad():
            encoder_hidden_states = self.encode_text(texts, self.tokenizer, self.text_encoder, 
                                                   position_encode=self.position_encoding, 
                                                   use_clip=True, max_length=max_length)
        encoder_hidden_states = encoder_hidden_states.to(dtype)
        image_embeddings = encoder_hidden_states

        # 3. Encode images to latent space using SVD's VAE
        # This compresses RGB images to a lower-dimensional latent representation
        needs_upcasting = self.pipeline.vae.dtype == torch.float16 and self.pipeline.vae.config.force_upcast
        
        if pixel_values.shape[-3] == 4:
            # Input is already in latent space
            image_latents = pixel_values/vae.config.scaling_factor
        else:
            # Encode RGB images to latent space
            image_latents = self.pipeline._encode_vae_image(pixel_values, device, num_videos_per_prompt, False)
        image_latents = image_latents.to(image_embeddings.dtype)

        # 4. Prepare latents for temporal processing
        # Repeat single image latents across time dimension to create video latents
        num_frames = 16
        image_latents = image_latents.unsqueeze(1).repeat(1, num_frames, 1, 1, 1)

        # 5. Set up SVD-specific conditioning (frame rate, motion bucket, etc.)
        fps=4
        motion_bucket_id=127
        added_time_ids = self.pipeline._get_add_time_ids(
            fps,
            motion_bucket_id,
            0,
            image_embeddings.dtype,
            batch_size,
            num_videos_per_prompt,
            False,
        )
        added_time_ids = added_time_ids.to(device)

        # 6. Set up diffusion timesteps
        # The timestep controls what level of "noise" we add, affecting feature abstraction
        self.pipeline.scheduler.set_timesteps(timestep, device=device)
        timesteps = self.pipeline.scheduler.timesteps

        # 7. Prepare noise latents for diffusion process
        num_channels_latents = self.pipeline.unet.config.in_channels
        latents = self.pipeline.prepare_latents(
            batch_size * num_videos_per_prompt,
            num_frames,
            num_channels_latents,
            height,
            width,
            image_embeddings.dtype,
            device,
            None,
            None,
        )

        # 8. Run (partial) diffusion process to extract features
        for i, t in enumerate(timesteps):
            # Determine whether to run complete forward pass or stop early for feature extraction
            if i == step_time - 1:
                complete = False  # Stop early to extract intermediate features
            else:
                complete = True   # Run full forward pass

            # Prepare input for UNet
            latent_model_input = latents
            latent_model_input = self.pipeline.scheduler.scale_model_input(latent_model_input, t)

            # Concatenate image conditioning with noisy latents
            # This tells the model what the current frame looks like
            latent_model_input = torch.cat([latent_model_input, image_latents], dim=2)

            # 9. Extract features from UNet at specified layer
            # This is where the magic happens - we get features that encode "what happens next"
            feature_pred = self.step_unet(
                latent_model_input,
                t,
                encoder_hidden_states=image_embeddings,  # Text conditioning
                added_time_ids=added_time_ids,           # SVD-specific conditioning
                use_layer_idx=extract_layer_idx,         # Which layer to extract from
                all_layer = all_layer,                   # Extract from all layers vs single layer
                complete = complete,                     # Whether to run full forward pass
            )[0]

            # If we're extracting features (not running full diffusion), stop here
            if not complete:
                break

            # Continue diffusion process if running full forward pass
            latents = self.pipeline.scheduler.step(feature_pred, t, latents).prev_sample

        return feature_pred

    def step_unet(
        self,
        sample: torch.Tensor,                 # Input latents [batch*frames, channels, height, width]
        timestep: Union[torch.Tensor, float, int],  # Diffusion timestep
        encoder_hidden_states: torch.Tensor,  # Text embeddings [batch*frames, seq_len, dim]
        added_time_ids: torch.Tensor,         # Additional time conditioning
        use_layer_idx: int = 5,               # Which UNet layer to extract features from
        all_layer: bool = False,              # Extract from all layers vs single layer
        complete: bool = False,               # Run complete forward pass vs extract features
    ) :
        """
        Run UNet forward pass and extract features from specified layer.
        
        This method implements the core feature extraction by running SVD's UNet up to
        a specific layer and returning the intermediate representations. These features
        encode what the model "thinks" will happen next in the video.
        
        Args:
            sample: Noisy latents to denoise [batch*frames, channels, H, W]
            timestep: Current diffusion timestep
            encoder_hidden_states: Text conditioning [batch*frames, seq_len, dim]
            added_time_ids: SVD-specific time conditioning
            use_layer_idx: Which UNet layer to extract from (0,1,2)
            all_layer: Extract features from all layers
            complete: Whether to run complete denoising or extract features
            
        Returns:
            tuple: Extracted features at specified abstraction level
        """
        
        # 1. Process timestep embeddings
        # Convert timestep to tensor format if needed
        timesteps = timestep
        if not torch.is_tensor(timesteps):
            is_mps = sample.device.type == "mps"
            if isinstance(timestep, float):
                dtype = torch.float32 if is_mps else torch.float64
            else:
                dtype = torch.int32 if is_mps else torch.int64
            timesteps = torch.tensor([timesteps], dtype=dtype, device=sample.device)
        elif len(timesteps.shape) == 0:
            timesteps = timesteps[None].to(sample.device)

        # Broadcast timestep to batch dimension
        batch_size, num_frames = sample.shape[:2]
        timesteps = timesteps.expand(batch_size)

        # 2. Create time embeddings
        # These tell the UNet what "level of noise" we're at in the diffusion process
        t_emb = self.pipeline.unet.time_proj(timesteps)
        t_emb = t_emb.to(dtype=sample.dtype)
        emb = self.pipeline.unet.time_embedding(t_emb)

        # Add SVD-specific time conditioning (fps, motion bucket, etc.)
        time_embeds = self.pipeline.unet.add_time_proj(added_time_ids.flatten())
        time_embeds = time_embeds.reshape((batch_size, -1))
        time_embeds = time_embeds.to(emb.dtype)
        aug_emb = self.pipeline.unet.add_embedding(time_embeds)
        emb = emb + aug_emb

        # 3. Prepare inputs for UNet processing
        # Flatten batch and frames for efficient processing
        sample = sample.flatten(0, 1)  # [batch*frames, channels, H, W]
        # Repeat embeddings for each frame
        emb = emb.repeat_interleave(num_frames, dim=0)
        encoder_hidden_states = encoder_hidden_states.repeat_interleave(num_frames, dim=0)

        # 4. Initial convolution layer
        sample = self.pipeline.unet.conv_in(sample)

        # Image-only indicator (for SVD compatibility)
        image_only_indicator = torch.zeros(batch_size, num_frames, dtype=sample.dtype, device=sample.device)

        # 5. Encoder (downsampling) blocks
        # These progressively reduce spatial resolution while increasing feature dimension
        down_block_res_samples = (sample,)
        for downsample_block in self.pipeline.unet.down_blocks:
            if hasattr(downsample_block, "has_cross_attention") and downsample_block.has_cross_attention:
                # Blocks with text cross-attention (for language conditioning)
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,                           # Time embedding
                    encoder_hidden_states=encoder_hidden_states,  # Text conditioning
                    image_only_indicator=image_only_indicator,
                )
            else:
                # Blocks without cross-attention
                sample, res_samples = downsample_block(
                    hidden_states=sample,
                    temb=emb,
                    image_only_indicator=image_only_indicator,
                )

            down_block_res_samples += res_samples

        # 6. Middle block (bottleneck)
        # This captures the highest-level semantic information
        sample = self.pipeline.unet.mid_block(
            hidden_states=sample,
            temb=emb,
            encoder_hidden_states=encoder_hidden_states,
            image_only_indicator=image_only_indicator,
        )

        feature_list = []

        # 7. Decoder (upsampling) blocks - THIS IS WHERE WE EXTRACT FEATURES
        # Different layers capture different levels of abstraction:
        # Layer 0: High-level semantic features (good for goal understanding)
        # Layer 1: Mid-level spatial-temporal features (good for action prediction)  
        # Layer 2: Low-level detailed features (good for precise manipulation)
        for i, upsample_block in enumerate(self.pipeline.unet.up_blocks):
            # Get skip connections from encoder
            res_samples = down_block_res_samples[-len(upsample_block.resnets) :]
            down_block_res_samples = down_block_res_samples[: -len(upsample_block.resnets)]

            # Run upsampling block
            if hasattr(upsample_block, "has_cross_attention") and upsample_block.has_cross_attention:
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    encoder_hidden_states=encoder_hidden_states,
                    image_only_indicator=image_only_indicator,
                )
            else:
                sample = upsample_block(
                    hidden_states=sample,
                    temb=emb,
                    res_hidden_states_tuple=res_samples,
                    image_only_indicator=image_only_indicator,
                )
                
            # Collect features from intermediate layers (if extracting from all layers)
            if i < use_layer_idx:
                # Upsample to match target layer resolution
                factor = 2**(use_layer_idx - i)
                feature_list.append(torch.nn.functional.interpolate(sample,scale_factor=factor))
                
            # Extract features at target layer
            if i == use_layer_idx and not complete:
                feature_list.append(sample)
                break

        # 8. Return extracted features or complete denoising
        if not complete:
            # FEATURE EXTRACTION MODE: Return intermediate features
            if all_layer:
                # Concatenate features from all layers
                sample = torch.cat(feature_list, dim=1)
                sample = sample.reshape(batch_size, num_frames, *sample.shape[1:])
            else:
                # Return features from target layer only
                sample = sample.reshape(batch_size, num_frames, *sample.shape[1:])
            return (sample,)

        else:
            # COMPLETE DENOISING MODE: Finish the forward pass
            sample = self.pipeline.unet.conv_norm_out(sample)
            sample = self.pipeline.unet.conv_act(sample)
            sample = self.pipeline.unet.conv_out(sample)
            sample = sample.reshape(batch_size, num_frames, *sample.shape[1:])
            return (sample,)

    @torch.no_grad()
    def encode_text(self, texts, tokenizer, text_encoder, img_cond=None, img_cond_mask=None, img_encoder=None, position_encode=True, use_clip=False, max_length=20):
        """
        Encode text instructions using CLIP text encoder with optional positional embeddings.
        
        This method converts natural language instructions like "pick up the red block"
        into rich text embeddings that can guide the video prediction process.
        
        Args:
            texts: List of text instructions
            tokenizer: CLIP tokenizer
            text_encoder: CLIP text encoder  
            position_encode: Whether to add positional embeddings
            use_clip: Use CLIP vs other text encoders
            max_length: Maximum text sequence length
            
        Returns:
            torch.Tensor: Text embeddings [batch, seq_len, dim]
        """
        
        def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
            """
            Generate sinusoidal positional embeddings.
            
            This adds positional information to text embeddings, helping the model
            understand the sequential nature of language instructions.
            
            Args:
                embed_dim: Embedding dimension 
                pos: Position indices to encode
                
            Returns:
                np.ndarray: Positional embeddings [seq_len, embed_dim]
            """
            assert embed_dim % 2 == 0
            omega = np.arange(embed_dim // 2, dtype=np.float64)
            omega /= embed_dim / 2.
            omega = 1. / 10000**omega  # (D/2,)

            pos = pos.reshape(-1)  # (M,)
            out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

            emb_sin = np.sin(out) # (M, D/2)
            emb_cos = np.cos(out) # (M, D/2)

            emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
            return emb
        
        with torch.no_grad():
            if use_clip:
                # Use CLIP text encoder (recommended for VPP)
                inputs = tokenizer(texts, padding='max_length', return_tensors="pt",truncation=True, max_length=max_length).to(text_encoder.device)
                outputs = text_encoder(**inputs)
                encoder_hidden_states = outputs.last_hidden_state # [batch, seq_len, 512]
                
                # Add positional embeddings to improve temporal understanding
                if position_encode:
                    embed_dim, pos_num = encoder_hidden_states.shape[-1], encoder_hidden_states.shape[1]
                    pos = np.arange(pos_num,dtype=np.float64)

                    position_encode = get_1d_sincos_pos_embed_from_grid(embed_dim, pos)
                    position_encode = torch.tensor(position_encode, device=encoder_hidden_states.device, dtype=encoder_hidden_states.dtype, requires_grad=False)

                    encoder_hidden_states += position_encode
                assert encoder_hidden_states.shape[-1] == 512

                # Optional: Add image conditioning (for multi-modal instructions)
                if img_encoder is not None:
                    assert img_cond is not None
                    assert img_cond_mask is not None
                    
                    img_cond = img_cond.to(img_encoder.device)
                    if len(img_cond.shape) == 5:
                        img_cond = img_cond.squeeze(1)
                    
                    # Encode reference images
                    img_hidden_states = img_encoder(img_cond).image_embeds
                    img_hidden_states[img_cond_mask] = 0.0
                    img_hidden_states = img_hidden_states.unsqueeze(1).expand(-1,encoder_hidden_states.shape[1],-1)
                    assert img_hidden_states.shape[-1] == 512
                    
                    # Concatenate text and image embeddings
                    encoder_hidden_states = torch.cat([encoder_hidden_states, img_hidden_states], dim=-1)
                    assert encoder_hidden_states.shape[-1] == 1024
                else:
                    # Duplicate text embeddings to match expected dimension
                    encoder_hidden_states = torch.cat([encoder_hidden_states, encoder_hidden_states], dim=-1)
            
            else:
                # Use alternative text encoder (not recommended for VPP)
                inputs = tokenizer(texts, padding='max_length', return_tensors="pt",truncation=True, max_length=32).to(text_encoder.device)
                outputs = text_encoder(**inputs)
                encoder_hidden_states = outputs.last_hidden_state # [batch, 32, 1024]
                assert encoder_hidden_states.shape[1:] == (32,1024)

        return encoder_hidden_states


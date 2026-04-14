"""
VPP Policy with Sparse Gated Video Token Conditioning

Architecture:
    Human demo → Frozen Wan DiT → SparseGatedTokenConditioner → gated tokens
    Robot camera → DINOv2 → obs tokens → VideoConditioningStack (cross-attn to gated tokens)
    Enriched obs tokens → GCDenoiser → robot actions

The sparse gate learns which video tokens are task-relevant (hand-object
interaction, placement targets) vs irrelevant (background, embodiment).
The policy cross-attends to selected tokens at every step.
"""

import math
import os
import sys
from functools import partial

import torch
import torch.nn as nn
import pytorch_lightning as pl
import einops
from einops import rearrange
from typing import Optional

DIFFSYNTH_PATH = "/home/zhiyuan/Codes/DiffSynth-Studio"
if DIFFSYNTH_PATH not in sys.path:
    sys.path.insert(0, DIFFSYNTH_PATH)

from policy_models.edm_diffusion.score_wrappers import GCDenoiser
from policy_models.edm_diffusion.gc_sampling import *
from policy_models.edm_diffusion import utils as edm_utils
from policy_models.module.sparse_gate import SparseGatedTokenConditioner
from policy_models.module.video_cross_attention import VideoConditioningStack


class VPP_Policy_DemoGoal(pl.LightningModule):
    """
    Robot policy conditioned on sparse-gated video demo tokens.

    Video tokens replace text as the task specification.
    No SVD, no Video Former, no single-vector bottleneck.
    """

    def __init__(
        self,
        # Policy
        action_dim: int = 7,
        action_seq_len: int = 10,
        obs_seq_len: int = 1,
        latent_dim: int = 384,
        multistep: int = 10,
        # Diffusion
        sampler_type: str = 'ddim',
        num_sampling_steps: int = 10,
        sigma_data: float = 0.5,
        sigma_min: float = 0.001,
        sigma_max: float = 80.0,
        noise_scheduler: str = 'exponential',
        sigma_sample_density_type: str = 'loglogistic',
        # Sparse gate
        wan_feature_dim: int = 1536,
        lambda_sparse: float = 0.01,
        # Video cross-attention
        n_cross_attn_layers: int = 4,
        n_cross_attn_heads: int = 8,
        # DINOv2
        dino_model_name: str = 'dinov2_vits14',
        n_obs_tokens: int = 64,
        # Optimizer
        optimizer: dict = None,
        lr_scheduler: dict = None,
        use_lr_scheduler: bool = True,
        # Goal mode: controls what conditioning signal the policy uses
        # 'demo'      — video demo only (our main method)
        # 'text'      — text only (baseline, requires CLIP)
        # 'text+demo' — both text and video concatenated (always-on DeL-TaCo-style)
        # 'none'      — no conditioning (lower bound)
        goal_mode: str = 'demo',
        use_text_encoder: bool = True,  # Load CLIP text encoder for text path
        clip_model_name: str = 'ViT-B/32',
        seed: int = 42,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.goal_mode = goal_mode
        self.action_dim = action_dim
        self.multistep = multistep
        self.rollout_step_counter = 0
        self.pred_action_seq = None

        # Diffusion config
        self.sampler_type = sampler_type
        self.num_sampling_steps = num_sampling_steps
        self.noise_scheduler = noise_scheduler
        self.sigma_data = sigma_data
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_sample_density_type = sigma_sample_density_type
        self.optimizer_config = optimizer or {}
        self.lr_scheduler_config = lr_scheduler
        self.use_lr_scheduler = use_lr_scheduler

        # ── DINOv2 observation encoder (frozen) ──────────────────
        self.dino = torch.hub.load('facebookresearch/dinov2', dino_model_name)
        self.dino.eval()
        for p in self.dino.parameters():
            p.requires_grad = False
        dino_dim = self.dino.embed_dim
        self.obs_proj = nn.Linear(dino_dim, latent_dim)
        self.obs_queries = nn.Parameter(torch.randn(1, n_obs_tokens, latent_dim) * 0.02)
        self.obs_cross_attn = nn.MultiheadAttention(
            embed_dim=latent_dim, num_heads=8, batch_first=True
        )
        self.obs_norm = nn.LayerNorm(latent_dim)
        self.n_obs_tokens = n_obs_tokens

        # ── Sparse Gated Token Conditioner (NEW — paper's core) ──
        self.sparse_gate = SparseGatedTokenConditioner(
            input_dim=wan_feature_dim,
            output_dim=latent_dim,
            lambda_sparse=lambda_sparse,
        )

        # ── Video Cross-Attention Stack ──────────────────────────
        self.video_conditioning = VideoConditioningStack(
            dim=latent_dim,
            n_layers=n_cross_attn_layers,
            n_heads=n_cross_attn_heads,
        )

        # ── CLIP Text Encoder (frozen, for text-conditioned path) ──
        # Required for P3 zero-crossing test: gain from video should be ~0
        # when text is unambiguous. We need a real text baseline.
        self.use_text_encoder = use_text_encoder
        if use_text_encoder:
            import clip
            self.clip_model, _ = clip.load(clip_model_name, device='cpu')
            self.clip_model.eval()
            for p in self.clip_model.parameters():
                p.requires_grad = False
            clip_dim = self.clip_model.text_projection.shape[-1]  # 512 for ViT-B/32
            # Project CLIP text to same dim as video tokens, reshape as 1 "text token"
            self.text_proj = nn.Linear(clip_dim, latent_dim)
            self.clip_tokenize = clip.tokenize
        else:
            self.clip_model = None
            self.text_proj = None

        # ── GCDenoiser policy head ───────────────────────────────
        # Goal path receives enriched obs tokens (already cross-attended with video).
        # We keep goal_conditioned=True and feed a dummy goal to satisfy the interface.
        self.model = GCDenoiser(
            action_dim=action_dim,
            obs_dim=latent_dim,
            goal_dim=latent_dim,
            num_tokens=n_obs_tokens,
            goal_window_size=1,
            obs_seq_len=obs_seq_len,
            act_seq_len=action_seq_len,
            device=self.device,
            sigma_data=sigma_data,
        )

    # ── Interface methods (for training script) ──────────────────

    def process_device(self):
        self.dino = self.dino.to(self.device)
        if self.use_text_encoder and self.clip_model is not None:
            self.clip_model = self.clip_model.to(self.device)

    def on_train_start(self):
        pass

    def forward(self, batch):
        return self.training_step(batch)

    def validation_step(self, batch):
        with torch.no_grad():
            obs_tokens = self.encode_obs(
                batch["rgb_obs"]["rgb_static"].to(self.device),
                batch["rgb_obs"]["rgb_gripper"].to(self.device),
            )
            video_tokens, _ = self.encode_video(batch)
            enriched_obs = self.video_conditioning(obs_tokens, video_tokens)
            state = {'state_images': enriched_obs, 'modality': 'lang'}

            self.model.eval()
            sigmas = self.get_noise_schedule(self.num_sampling_steps, self.noise_scheduler)
            B = enriched_obs.shape[0]
            x_t = torch.randn(B, self.hparams.action_seq_len, self.action_dim,
                              device=self.device) * self.sigma_max
            dummy_goal = torch.zeros(B, 1, self.hparams.latent_dim, device=self.device)
            action_pred = sample_ddim(self.model, state, x_t, dummy_goal, sigmas, disable=True)

            actions_gt = batch["actions"].to(self.device)
            val_loss = torch.nn.functional.mse_loss(action_pred, actions_gt)
        return {"validation_loss": val_loss}

    # ── Optimizer ────────────────────────────────────────────────

    def configure_optimizers(self):
        wd = self.optimizer_config.get('transformer_weight_decay', 0.05) \
            if isinstance(self.optimizer_config, dict) \
            else self.optimizer_config.transformer_weight_decay
        lr = self.optimizer_config.get('learning_rate', 1e-4) \
            if isinstance(self.optimizer_config, dict) \
            else self.optimizer_config.learning_rate
        betas = self.optimizer_config.get('betas', [0.9, 0.9]) \
            if isinstance(self.optimizer_config, dict) \
            else self.optimizer_config.betas

        optim_groups = [
            {"params": self.model.inner_model.parameters(), "weight_decay": wd},
            {"params": self.sparse_gate.parameters(), "weight_decay": wd},
            {"params": self.video_conditioning.parameters(), "weight_decay": wd},
            {"params": self.obs_proj.parameters(), "weight_decay": wd},
            {"params": [self.obs_queries], "weight_decay": 0.0},
            {"params": self.obs_cross_attn.parameters(), "weight_decay": wd},
            {"params": self.obs_norm.parameters(), "weight_decay": 0.0},
        ]
        if self.use_text_encoder and self.text_proj is not None:
            optim_groups.append(
                {"params": self.text_proj.parameters(), "weight_decay": wd}
            )

        optimizer = torch.optim.AdamW(optim_groups, lr=lr, betas=tuple(betas))
        result = {"optimizer": optimizer}
        if self.use_lr_scheduler and self.lr_scheduler_config:
            from omegaconf import OmegaConf
            lr_configs = OmegaConf.create(self.lr_scheduler_config)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=lr_configs.get("T_max", 100), eta_min=lr_configs.get("eta_min", 1e-6))
            result["lr_scheduler"] = {"scheduler": scheduler}
        return result

    # ── Observation encoding ─────────────────────────────────────

    def encode_obs(self, rgb_static, rgb_gripper):
        if rgb_static.dim() == 5:
            static_img = rgb_static[:, -1]
            gripper_img = rgb_gripper[:, -1]
        elif rgb_static.dim() == 4:
            static_img = rgb_static
            gripper_img = rgb_gripper
        else:
            raise ValueError(f"Expected 4D or 5D rgb, got {rgb_static.shape}")

        B = static_img.shape[0]
        with torch.no_grad():
            all_imgs = torch.cat([static_img, gripper_img], dim=0)
            if all_imgs.min() < 0:
                all_imgs = (all_imgs + 1.0) / 2.0
            mean = torch.tensor([0.485, 0.456, 0.406], device=all_imgs.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=all_imgs.device).view(1, 3, 1, 1)
            all_imgs = (all_imgs - mean) / std
            dino_out = self.dino.forward_features(all_imgs)
            patch_tokens = dino_out['x_norm_patchtokens']

        patch_tokens = self.obs_proj(patch_tokens)
        static_tokens, gripper_tokens = patch_tokens.chunk(2, dim=0)
        all_tokens = torch.cat([static_tokens, gripper_tokens], dim=1)

        queries = self.obs_queries.expand(B, -1, -1)
        obs_tokens, _ = self.obs_cross_attn(queries, all_tokens, all_tokens)
        obs_tokens = self.obs_norm(obs_tokens + queries)
        return obs_tokens

    # ── Video token encoding ─────────────────────────────────────

    def encode_video(self, batch):
        """Encode human demo video features through sparse gate. Returns (tokens, gate_weights)."""
        if 'demo_wan_features' not in batch:
            raise ValueError("Video encoding requires 'demo_wan_features' in batch")
        wan_feat = batch['demo_wan_features'].to(self.device)
        if wan_feat.dim() == 2:
            wan_feat = wan_feat.unsqueeze(0)
        gated_tokens, gate_weights = self.sparse_gate(wan_feat)
        return gated_tokens, gate_weights

    # ── Text encoding (for P3 baselines) ─────────────────────────

    def encode_text(self, texts):
        """
        Encode a batch of text strings into task tokens via CLIP.

        Args:
            texts: list of strings (batch_size)
        Returns:
            text_tokens: [B, 1, latent_dim] — one token per instruction
        """
        if not self.use_text_encoder:
            raise RuntimeError("Text encoder not loaded (use_text_encoder=False)")
        tokenized = self.clip_tokenize(texts, truncate=True).to(self.device)
        with torch.no_grad():
            text_features = self.clip_model.encode_text(tokenized).float()
            # [B, clip_dim] — normalize to unit norm (standard CLIP practice)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        # Project to latent_dim, treat as one "text token"
        text_tokens = self.text_proj(text_features).unsqueeze(1)  # [B, 1, latent_dim]
        return text_tokens

    # ── Task token encoding (routing by goal_mode) ───────────────

    def encode_task_tokens(self, batch, goal_mode=None):
        """
        Route to the right conditioning signal based on goal_mode.

        Returns:
            task_tokens: [B, N_tokens, latent_dim]
            aux: dict with 'gate_weights' if video was used, else None
        """
        mode = goal_mode or self.goal_mode
        B = self._infer_batch_size(batch)

        if mode == 'none':
            # Zero tokens: single zero vector as conditioning
            tokens = torch.zeros(B, 1, self.hparams.latent_dim, device=self.device)
            return tokens, {'gate_weights': None, 'mode': 'none'}

        elif mode == 'text':
            if 'lang_text' not in batch:
                raise ValueError("goal_mode='text' requires 'lang_text' in batch")
            texts = batch['lang_text']
            if isinstance(texts, str):
                texts = [texts]
            tokens = self.encode_text(texts)  # [B, 1, latent_dim]
            return tokens, {'gate_weights': None, 'mode': 'text'}

        elif mode == 'demo':
            video_tokens, gate_weights = self.encode_video(batch)
            return video_tokens, {'gate_weights': gate_weights, 'mode': 'demo'}

        elif mode == 'text+demo':
            # Concatenate text token with gated video tokens
            if 'lang_text' not in batch or 'demo_wan_features' not in batch:
                raise ValueError("goal_mode='text+demo' requires both lang_text and demo_wan_features")
            text_tokens = self.encode_text(batch['lang_text'])  # [B, 1, D]
            video_tokens, gate_weights = self.encode_video(batch)  # [B, M, D]
            tokens = torch.cat([text_tokens, video_tokens], dim=1)
            return tokens, {'gate_weights': gate_weights, 'mode': 'text+demo'}

        else:
            raise ValueError(f"Unknown goal_mode: {mode}")

    def _infer_batch_size(self, batch):
        """Get batch size from whichever field is available."""
        if 'rgb_obs' in batch and 'rgb_static' in batch['rgb_obs']:
            return batch['rgb_obs']['rgb_static'].shape[0]
        if 'demo_wan_features' in batch:
            wan = batch['demo_wan_features']
            return wan.shape[0] if wan.dim() == 3 else 1
        if 'lang_text' in batch:
            lt = batch['lang_text']
            return len(lt) if isinstance(lt, list) else 1
        return 1

    # ── Diffusion utils ──────────────────────────────────────────

    def make_sample_density(self):
        if self.sigma_sample_density_type == 'loglogistic':
            return partial(edm_utils.rand_log_logistic,
                          loc=math.log(self.sigma_data), scale=0.5,
                          min_value=self.sigma_min, max_value=self.sigma_max)
        elif self.sigma_sample_density_type == 'loguniform':
            return partial(edm_utils.rand_log_uniform,
                          min_value=self.sigma_min, max_value=self.sigma_max)
        raise ValueError(f'Unknown: {self.sigma_sample_density_type}')

    def get_noise_schedule(self, n_steps, schedule_type):
        if schedule_type == 'karras':
            return get_sigmas_karras(n_steps, self.sigma_min, self.sigma_max, 7, self.device)
        elif schedule_type == 'exponential':
            return get_sigmas_exponential(n_steps, self.sigma_min, self.sigma_max, self.device)
        raise ValueError(f'Unknown: {schedule_type}')

    # ── Training ─────────────────────────────────────────────────

    def training_step(self, batch, batch_idx=0):
        """
        Training step. Routes conditioning signal via self.goal_mode.

        Supports: 'none' (no cond), 'text' (CLIP text), 'demo' (video), 'text+demo'.
        """
        total_loss = torch.tensor(0.0, device=self.device)

        if "rgb_obs" not in batch or "actions" not in batch:
            raise ValueError("training_step requires rgb_obs and actions")

        # 1. Encode observations (always)
        obs_tokens = self.encode_obs(
            batch["rgb_obs"]["rgb_static"].to(self.device),
            batch["rgb_obs"]["rgb_gripper"].to(self.device),
        )
        n_robot = obs_tokens.shape[0]

        # 2. Encode task tokens based on goal_mode
        task_tokens, aux = self.encode_task_tokens(batch)
        # Truncate to robot batch (important if batch has extra human-only samples)
        task_tokens_robot = task_tokens[:n_robot]

        # 3. Cross-attend obs → task tokens
        enriched_obs = self.video_conditioning(obs_tokens, task_tokens_robot)
        state = {'state_images': enriched_obs, 'modality': 'lang'}

        # Dummy goal (GCDenoiser interface satisfaction)
        dummy_goal = torch.zeros(n_robot, 1, self.hparams.latent_dim, device=self.device)

        # 4. Action diffusion loss
        actions = batch["actions"][:n_robot].to(self.device)
        self.model.train()
        sigmas = self.make_sample_density()(shape=(n_robot,), device=self.device)
        noise = torch.randn_like(actions)
        loss, _ = self.model.loss(state, actions, dummy_goal, noise, sigmas)
        action_loss = loss.mean()
        total_loss = total_loss + action_loss

        # 5. Sparsity loss (only if video was used)
        if aux.get('gate_weights') is not None:
            sparse_loss = self.sparse_gate.sparsity_loss(aux['gate_weights'])
            total_loss = total_loss + sparse_loss
            stats = self.sparse_gate.get_selection_stats(aux['gate_weights'])
            self.log("train/sparse_loss", sparse_loss.item())
            self.log("train/n_selected", stats['n_selected'])
            self.log("train/mean_gate", stats['mean_gate'])

        self.log(f"train/action_loss_{aux['mode']}", action_loss.item())
        self.log("train/total_loss", total_loss.item())
        return total_loss

    # ── Inference ─────────────────────────────────────────────────

    def eval_forward(self, obs, goal):
        """
        CALVIN/LIBERO-compatible inference. Routes via goal_mode.
        goal is a dict that may contain lang_text and/or demo_wan_features.
        """
        obs_tokens = self.encode_obs(
            obs["rgb_obs"]["rgb_static"].to(self.device),
            obs["rgb_obs"]["rgb_gripper"].to(self.device),
        )
        task_tokens, _ = self.encode_task_tokens(goal)
        enriched_obs = self.video_conditioning(obs_tokens, task_tokens)
        state = {'state_images': enriched_obs, 'modality': 'lang'}

        self.model.eval()
        sigmas = self.get_noise_schedule(self.num_sampling_steps, self.noise_scheduler)
        B = enriched_obs.shape[0]
        x_t = torch.randn(B, self.hparams.action_seq_len, self.action_dim,
                          device=self.device) * self.sigma_max
        dummy_goal = torch.zeros(B, 1, self.hparams.latent_dim, device=self.device)
        x_0 = sample_ddim(self.model, state, x_t, dummy_goal, sigmas, disable=True)
        return x_0

    def step(self, obs, goal):
        if self.rollout_step_counter % self.multistep == 0:
            self.pred_action_seq = self.eval_forward(obs, goal)
        current_action = self.pred_action_seq[0, self.rollout_step_counter]
        if len(current_action.shape) == 2:
            current_action = einops.rearrange(current_action, 'b d -> b 1 d')
        self.rollout_step_counter += 1
        if self.rollout_step_counter == self.multistep:
            self.rollout_step_counter = 0
        return current_action

    def reset(self):
        self.pred_action_seq = None
        self.rollout_step_counter = 0

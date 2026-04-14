"""
Step 0: Extract Wan2.1 DiT features from demonstration videos.

Loads DiT + VAE via DiffSynth-Studio's pipeline. Skips text encoder loading
by using preloaded model list. Features extracted via forward hooks on DiT blocks.

Usage:
    # Synthetic test (no video files needed):
    python step0_extract_wan_features.py --wan_model_dir /path/to/Wan2.1-VACE-1.3B --test

    # Batch extraction:
    python step0_extract_wan_features.py --wan_model_dir /path/to/Wan2.1-VACE-1.3B \
        --video_dir /path/to/videos --output_dir ./data/wan_features
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

DIFFSYNTH_PATH = "/home/zhiyuan/Codes/DiffSynth-Studio"

# Bypass DiffSynth's __init__.py which imports torchaudio and other heavy deps.
# We only need the model definition files, not the full pipeline.
import importlib
import types

# Create a minimal diffsynth package that avoids the full import chain
diffsynth_pkg = types.ModuleType("diffsynth")
diffsynth_pkg.__path__ = [os.path.join(DIFFSYNTH_PATH, "diffsynth")]
diffsynth_pkg.__package__ = "diffsynth"
sys.modules["diffsynth"] = diffsynth_pkg

# Pre-register sub-packages to avoid __init__.py triggers
for sub in ["models", "core"]:
    mod = types.ModuleType(f"diffsynth.{sub}")
    mod.__path__ = [os.path.join(DIFFSYNTH_PATH, "diffsynth", *sub.split("."))]
    mod.__package__ = f"diffsynth.{sub}"
    sys.modules[f"diffsynth.{sub}"] = mod

# Load core.gradient properly (needed by DiT)
gradient_spec = importlib.util.spec_from_file_location(
    "diffsynth.core.gradient",
    os.path.join(DIFFSYNTH_PATH, "diffsynth/core/gradient/__init__.py"),
    submodule_search_locations=[os.path.join(DIFFSYNTH_PATH, "diffsynth/core/gradient")]
)
gradient_mod = importlib.util.module_from_spec(gradient_spec)
sys.modules["diffsynth.core.gradient"] = gradient_mod
gradient_spec.loader.exec_module(gradient_mod)

sys.path.insert(0, DIFFSYNTH_PATH)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wan_model_dir", type=str, required=True)
    parser.add_argument("--video_dir", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default="./data/wan_features")
    parser.add_argument("--extract_layer", type=int, default=15)
    parser.add_argument("--timestep", type=float, default=0.5)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--test", action="store_true", help="Run synthetic test")
    return parser.parse_args()


class WanFeatureExtractor:
    """Minimal Wan feature extractor via direct model loading."""

    def __init__(self, model_dir: str, extract_layer: int = 15, device: str = "cuda:0"):
        self.device = device
        self.extract_layer = extract_layer
        self._hooked_features = None

        print(f"Loading Wan2.1 from {model_dir}...")
        self._load_models(model_dir)
        self._register_hook()

    def _load_models(self, model_dir: str):
        model_dir = Path(model_dir)

        # --- Load VAE ---
        vae_path = model_dir / "Wan2.1_VAE.pth"
        assert vae_path.exists(), f"VAE not found: {vae_path}"

        from diffsynth.models.wan_video_vae import WanVideoVAE
        self.vae = WanVideoVAE()
        vae_state = torch.load(str(vae_path), map_location="cpu")
        # Apply state dict conversion (Wan VAE uses 'model.' prefix)
        converter = WanVideoVAE.state_dict_converter()
        converted = converter.from_civitai(vae_state)
        self.vae.load_state_dict(converted, strict=False)
        self.vae = self.vae.to(self.device).eval()
        for p in self.vae.parameters():
            p.requires_grad = False
        print(f"  VAE loaded ({sum(p.numel() for p in self.vae.parameters()) / 1e6:.0f}M params)")

        # --- Load DiT ---
        dit_path = model_dir / "diffusion_pytorch_model.safetensors"
        assert dit_path.exists(), f"DiT not found: {dit_path}"

        from safetensors.torch import load_file
        dit_state = load_file(str(dit_path))

        # Infer architecture from state dict
        dim = dit_state["patch_embedding.weight"].shape[0]
        num_layers = sum(1 for k in dit_state if ".self_attn.q.weight" in k and k.startswith("blocks."))
        num_heads = dim // 128
        ffn_dim = dit_state["blocks.0.ffn.0.weight"].shape[0]
        text_dim = dit_state["text_embedding.0.weight"].shape[1]
        freq_dim = dit_state["time_embedding.0.weight"].shape[1]
        in_dim = dit_state["patch_embedding.weight"].shape[1]
        out_dim = dit_state["head.head.weight"].shape[0] // (1 * 2 * 2)  # patch_size product

        print(f"  DiT: dim={dim}, layers={num_layers}, heads={num_heads}, text_dim={text_dim}")

        from diffsynth.models.wan_video_dit import WanModel
        self.dit = WanModel(
            dim=dim, in_dim=in_dim, ffn_dim=ffn_dim, out_dim=out_dim,
            text_dim=text_dim, freq_dim=freq_dim, eps=1e-6,
            patch_size=(1, 2, 2), num_heads=num_heads,
            num_layers=num_layers, has_image_input=False,
        )
        self.dit.load_state_dict(dit_state, strict=False)

        # Monkey-patch patchify to also return grid dimensions (f, h, w)
        # Some DiffSynth versions have this mismatch in forward()
        original_patchify = self.dit.patchify
        ps = self.dit.patch_size  # (1, 2, 2)
        def patched_patchify(x, **kwargs):
            # x: [B, C, F, H, W]
            f, h, w = x.shape[2] // ps[0], x.shape[3] // ps[1], x.shape[4] // ps[2]
            out = original_patchify(x, **kwargs)
            if isinstance(out, tuple):
                return out
            # Flatten spatial dims: [B, C, f, h, w] -> [B, f*h*w, C]
            out = out.flatten(2).transpose(1, 2)
            return out, (f, h, w)
        self.dit.patchify = patched_patchify

        self.dit = self.dit.to(device=self.device, dtype=torch.float16).eval()
        for p in self.dit.parameters():
            p.requires_grad = False
        print(f"  DiT loaded ({sum(p.numel() for p in self.dit.parameters()) / 1e6:.0f}M params)")

        torch.cuda.empty_cache()
        print(f"  VRAM after loading: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    def _register_hook(self):
        def hook_fn(module, input, output):
            self._hooked_features = output.detach().float()
        self.dit.blocks[self.extract_layer].register_forward_hook(hook_fn)
        print(f"  Hook on block {self.extract_layer}")

    @torch.no_grad()
    def extract(self, video_tensor: torch.Tensor, timestep: float = 0.5):
        """
        Args:
            video_tensor: [B, C, F, H, W] in [0, 1]
        Returns:
            features: [B, N_tokens, dim] DiT intermediate features
        """
        B = video_tensor.shape[0]

        # VAE encode: expects list of [C, F, H, W] tensors in [-1, 1]
        video_normalized = video_tensor * 2.0 - 1.0
        video_list = [v.to(torch.float32) for v in video_normalized]
        latents = self.vae.encode(video_list, self.device)  # [B, C_lat, F', H', W']
        latents = latents.to(torch.float16)

        # Add noise
        noise = torch.randn_like(latents)
        t_val = torch.tensor([timestep], device=self.device, dtype=torch.float16)
        noisy = timestep * noise + (1.0 - timestep) * latents

        # Empty text context
        context = torch.zeros(B, 1, 4096, device=self.device, dtype=torch.float16)

        # Forward (hook captures features)
        self._hooked_features = None
        self.dit(noisy, t_val.expand(B), context)

        assert self._hooked_features is not None, \
            f"Hook on block {self.extract_layer} did not fire!"

        features = self._hooked_features  # [B, N_tokens, dim]
        return features

    def extract_from_file(self, path: str, num_frames=16, h=256, w=256):
        """Extract from a video file."""
        import torchvision.io
        video, _, _ = torchvision.io.read_video(str(path), pts_unit='sec')
        T_total = video.shape[0]

        # Uniform frame sampling
        if T_total >= num_frames:
            idx = torch.linspace(0, T_total - 1, num_frames).long()
        else:
            idx = torch.arange(T_total)
            idx = torch.cat([idx, idx[-1:].expand(num_frames - T_total)])

        video = video[idx].permute(3, 0, 1, 2).float() / 255.0  # [C, F, H, W]
        video = F.interpolate(video.unsqueeze(0), size=(num_frames, h, w),
                              mode='trilinear', align_corners=False)
        return self.extract(video)


def run_test(args):
    """Synthetic test — validates the full extraction pipeline."""
    print("=" * 60)
    print("STEP 0 TEST: Wan Feature Extraction (synthetic video)")
    print("=" * 60)

    extractor = WanFeatureExtractor(args.wan_model_dir, args.extract_layer, args.device)

    video = torch.rand(1, 3, args.num_frames, args.height, args.width)
    print(f"\nInput: {list(video.shape)}")

    features = extractor.extract(video, args.timestep)
    print(f"Output: {list(features.shape)} (dim={features.shape[-1]})")
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    os.makedirs(args.output_dir, exist_ok=True)
    torch.save(features[0].cpu(), Path(args.output_dir) / "test_features.pt")
    print(f"\n[PASS] Wan extraction works. Features saved to {args.output_dir}/test_features.pt")


def run_batch(args):
    """Batch extraction from video directory."""
    video_dir = Path(args.video_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(list(video_dir.glob("**/*.mp4")) + list(video_dir.glob("**/*.avi")))
    assert files, f"No videos in {video_dir}"

    extractor = WanFeatureExtractor(args.wan_model_dir, args.extract_layer, args.device)

    manifest = {}
    for vf in tqdm(files, desc="Extracting"):
        rel = vf.relative_to(video_dir)
        out = output_dir / rel.with_suffix('.pt')
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            continue
        try:
            feat = extractor.extract_from_file(str(vf), args.num_frames, args.height, args.width)
            torch.save(feat[0].cpu(), out)
            manifest[str(rel)] = str(out)
        except Exception as e:
            print(f"  FAIL {vf}: {e}")

    with open(output_dir / "manifest.json", 'w') as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDone: {len(manifest)} videos. Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.2f}GB")


if __name__ == "__main__":
    args = parse_args()
    if args.test or args.video_dir is None:
        run_test(args)
    else:
        run_batch(args)

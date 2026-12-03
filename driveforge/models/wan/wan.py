import glob
import importlib
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch
from einops import rearrange, repeat
from PIL import Image
from tqdm import tqdm

from driveforge.configs import MODEL_CONFIGS
from ..modules.core import ModelConfig, gradient_checkpoint_forward, hash_model_file, load_model
from ..modules.diffusion import FlowMatchScheduler
from .wan_video_dit import WanModel, sinusoidal_embedding_1d
from .wan_video_text_encoder import HuggingfaceTokenizer


@dataclass
class WanVideoInputs:
    input_latents: torch.Tensor
    context: torch.Tensor
    y: Optional[torch.Tensor] = None
    first_frame_latents: Optional[torch.Tensor] = None
    control_latents: Optional[torch.Tensor] = None  # cond injection
    control_context_scale: float = 1.0  # cond injection


def _import_model_class(path: str):
    path = path.replace(".wan_world2.", ".wan.")
    module_name, class_name = path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name, package="driveforge.models"), class_name)


def _default_vram_config(dtype: torch.dtype, device):
    return {
        "offload_dtype": None,
        "offload_device": None,
        "onload_dtype": dtype,
        "onload_device": device,
        "preparing_dtype": dtype,
        "preparing_device": device,
        "computation_dtype": dtype,
        "computation_device": device,
    }


def _select_model_config(model_name: str, predicate=None):
    for config in MODEL_CONFIGS:
        if config["model_name"] != model_name:
            continue
        if predicate is None or predicate(config):
            return config
    return None


def _resolve_model_config_from_hint(path, model_config: Optional[ModelConfig] = None):
    paths = path if isinstance(path, list) else [path]
    basenames = {os.path.basename(p) for p in paths}
    model_id = (getattr(model_config, "model_id", None) or "").lower()

    if basenames & {"models_t5_umt5-xxl-enc-bf16.pth", "models_t5_umt5-xxl-enc-bf16.safetensors"}:
        return _select_model_config("wan_video_text_encoder")

    if basenames & {"Wan2.2_VAE.pth", "Wan2.2_VAE.safetensors"} or (
        "wan2.2" in model_id and basenames & {"vae.pth", "vae.safetensors"}
    ):
        return _select_model_config("wan_video_vae", lambda config: config["model_class"].endswith("WanVideoVAE38"))

    if basenames & {"Wan2.1_VAE.pth", "Wan2.1_VAE.safetensors"}:
        return _select_model_config("wan_video_vae", lambda config: config["model_class"].endswith("WanVideoVAE"))

    return None


def _resolve_model_config(path, model_config: Optional[ModelConfig] = None):
    hinted_config = _resolve_model_config_from_hint(path, model_config)
    if hinted_config is not None:
        return hinted_config

    model_hash = hash_model_file(path)
    matched_configs = [config for config in MODEL_CONFIGS if config["model_hash"] == model_hash]
    if matched_configs:
        for config in matched_configs:
            if config["model_name"] == "wan_video_dit":
                return config
        return matched_configs[0]
    raise ValueError(f"Cannot detect model type: {path}. Hash: {model_hash}")


def _load_model(path, dtype: torch.dtype, device, model_config: Optional[ModelConfig] = None):
    config = _resolve_model_config(path, model_config)
    model_class = _import_model_class(config["model_class"])
    converter = _import_model_class(config["state_dict_converter"]) if "state_dict_converter" in config else None
    model = load_model(
        model_class,
        path,
        config=config.get("extra_kwargs", {}),
        torch_dtype=dtype,
        device=device,
        state_dict_converter=converter,
        use_disk_map=True,
        vram_config=_default_vram_config(dtype, device),
    )
    return config["model_name"], model


def _resolve_model_path(model_config: ModelConfig):
    if model_config.path is not None:
        return model_config.path
    if model_config.origin_file_pattern:
        matches = sorted(glob.glob(model_config.origin_file_pattern))
        if matches:
            model_config.path = matches if len(matches) > 1 else matches[0]
            return model_config.path
    model_config.download_if_necessary()
    return model_config.path


class WanVideo(torch.nn.Module):
    """Minimal Wan video model without camera/action conditioning."""

    def __init__(
        self,
        dit: WanModel,
        vae: torch.nn.Module,
        text_encoder: torch.nn.Module,
        tokenizer: HuggingfaceTokenizer,
        device="cpu",
        torch_dtype=torch.bfloat16,
    ):
        super().__init__()
        self.dit = dit
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.scheduler = FlowMatchScheduler("Wan")
        self.scheduler.set_timesteps(1000, training=True)

    @classmethod
    def from_pretrained(
        cls,
        model_configs: list[ModelConfig],
        tokenizer_config: Optional[ModelConfig] = None,
        device="cpu",
        torch_dtype=torch.bfloat16,
    ):
        dit = vae = text_encoder = None
        _is_main = int(os.environ.get("LOCAL_RANK", 0)) == 0
        for model_config in tqdm(model_configs, desc="Loading WanVideo components", disable=not _is_main):
            model_path = _resolve_model_path(model_config)
            model_name, model = _load_model(model_path, torch_dtype, device, model_config)
            if model_name == "wan_video_dit" and dit is None:
                dit = model
            elif model_name == "wan_video_vae":
                vae = model
            elif model_name == "wan_video_text_encoder":
                text_encoder = model
            else:
                print(f"Ignoring unused WanVideo component: {model_name}")

        if tokenizer_config is None:
            tokenizer_config = ModelConfig(
                model_id="Wan-AI/Wan2.1-T2V-1.3B",
                origin_file_pattern="google/umt5-xxl/",
            )
        tokenizer_config.download_if_necessary()
        tokenizer = HuggingfaceTokenizer(name=tokenizer_config.path, seq_len=512, clean="whitespace")

        missing = [
            name
            for name, value in {"dit": dit, "vae": vae, "text_encoder": text_encoder}.items()
            if value is None
        ]
        if missing:
            raise ValueError(f"Missing required WanVideo component(s): {', '.join(missing)}")
        model = cls(dit, vae, text_encoder, tokenizer, device=device, torch_dtype=torch_dtype)
        model.eval()
        model.requires_grad_(False)
        return model

    def to(self, *args, **kwargs):
        device, dtype, _, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None:
            self.device = device
        if dtype is not None:
            self.torch_dtype = dtype
        return super().to(*args, **kwargs)

    def _maybe_grad(self, module: torch.nn.Module):
        needs_grad = module.training and any(p.requires_grad for p in module.parameters())
        return nullcontext() if needs_grad else torch.no_grad()

    def preprocess_image(self, image, min_value=-1, max_value=1):
        image = torch.tensor(np.array(image, dtype=np.float32), device=self.device, dtype=self.torch_dtype)
        image = image * ((max_value - min_value) / 255) + min_value
        return repeat(image, "H W C -> B C H W", B=1)

    def preprocess_video(self, video):
        frames = [self.preprocess_image(frame) for frame in video]
        return torch.stack(frames, dim=2)

    def check_resize_height_width(self, height, width, num_frames, verbose=1):
        height_div = self.vae.upsampling_factor * 2
        width_div = self.vae.upsampling_factor * 2
        if height % height_div != 0:
            height = (height + height_div - 1) // height_div * height_div
            if verbose > 0:
                print(f"height % {height_div} != 0, rounded to {height}.")
        if width % width_div != 0:
            width = (width + width_div - 1) // width_div * width_div
            if verbose > 0:
                print(f"width % {width_div} != 0, rounded to {width}.")
        if num_frames % 4 != 1:
            num_frames = (num_frames + 3) // 4 * 4 + 1
            if verbose > 0:
                print(f"num_frames % 4 != 1, rounded to {num_frames}.")
        return height, width, num_frames

    def generate_noise(self, shape, seed=None, rand_device="cpu"):
        generator = None if seed is None else torch.Generator(rand_device).manual_seed(seed)
        noise = torch.randn(shape, generator=generator, device=rand_device, dtype=torch.float32)
        return noise.to(dtype=self.torch_dtype, device=self.device)

    def vae_output_to_video(self, video_tensor, min_value=-1, max_value=1):
        video = rearrange(video_tensor, "c t h w -> t h w c")
        video = ((video - min_value) * (255 / (max_value - min_value))).clip(0, 255)
        video = video.to(device="cpu", dtype=torch.uint8).numpy()
        return [Image.fromarray(frame) for frame in video]

    def encode_prompt(self, prompt: str):
        ids, mask = self.tokenizer(prompt or "", return_mask=True, add_special_tokens=True)
        ids = ids.to(self.device)
        mask = mask.to(self.device)
        with self._maybe_grad(self.text_encoder):
            context = self.text_encoder(ids, mask)
        seq_lens = mask.gt(0).sum(dim=1).long()
        for i, seq_len in enumerate(seq_lens):
            context[i, seq_len:] = 0
        return context.to(dtype=self.torch_dtype, device=self.device)

    def encode_video(self, video, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video = self.preprocess_video(video)
        with self._maybe_grad(self.vae):
            latents = self.vae.encode(
                video,
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
        return latents.to(dtype=self.torch_dtype, device=self.device)

    def encode_fused_first_frame(self, image, height, width, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        if image is None or not getattr(self.dit, "fuse_vae_embedding_in_latents", False):
            return None
        image = self.preprocess_image(image.resize((width, height))).transpose(0, 1)
        with self._maybe_grad(self.vae):
            latents = self.vae.encode(
                [image],
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
        return latents.to(dtype=self.torch_dtype, device=self.device)

    def build_image_condition(
        self,
        image,
        num_frames: int,
        height: int,
        width: int,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ):
        if image is None or not getattr(self.dit, "require_vae_embedding", True):
            return None
        image = self.preprocess_image(image.resize((width, height)))
        zeros = torch.zeros(3, num_frames - 1, height, width, device=self.device, dtype=self.torch_dtype)
        vae_input = torch.cat([image.transpose(0, 1), zeros], dim=1)

        latent_h = height // self.vae.upsampling_factor
        latent_w = width // self.vae.upsampling_factor
        mask = torch.ones(1, num_frames, latent_h, latent_w, device=self.device, dtype=self.torch_dtype)
        mask[:, 1:] = 0
        mask = torch.cat([torch.repeat_interleave(mask[:, 0:1], repeats=4, dim=1), mask[:, 1:]], dim=1)
        mask = mask.view(1, mask.shape[1] // 4, 4, latent_h, latent_w).transpose(1, 2)[0]

        with self._maybe_grad(self.vae):
            image_latents = self.vae.encode(
                [vae_input],
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )[0]
        y = torch.cat([mask, image_latents.to(self.device, self.torch_dtype)], dim=0).unsqueeze(0)
        return y.to(dtype=self.torch_dtype, device=self.device)

    def prepare_inputs(
        self,
        data: dict,
        tiled=False,
        tile_size=(30, 52),
        tile_stride=(15, 26),
    ) -> WanVideoInputs:
        video = data["video"]
        height, width, num_frames = video[0].size[1], video[0].size[0], len(video)
        image = data.get("input_image", video[0])
        return WanVideoInputs(
            input_latents=self.encode_video(video, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride),
            context=self.encode_prompt(data.get("prompt", "")),
            y=self.build_image_condition(image, num_frames, height, width, tiled, tile_size, tile_stride),
            first_frame_latents=self.encode_fused_first_frame(image, height, width, tiled, tile_size, tile_stride),
        )

    def _is_forward_invocation(self, args, kwargs):
        if "latents" in kwargs and "timestep" in kwargs and "context" in kwargs:
            return True
        if len(args) >= 3 and all(torch.is_tensor(arg) for arg in args[:3]):
            return True
        return False

    @torch.no_grad()
    def generate(
        self,
        prompt: str = "",
        negative_prompt: str = "",
        input_image: Optional[Image.Image] = None,
        end_image: Optional[Image.Image] = None,
        input_video: Optional[list[Image.Image]] = None,
        denoising_strength: float = 1.0,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        cfg_scale: float = 5.0,
        cfg_merge: bool = False,
        switch_DiT_boundary: float = 0.875,
        num_inference_steps: int = 50,
        sigma_shift: float = 10.0,
        tiled: bool = True,
        tile_size: tuple[int, int] = (30, 52),
        tile_stride: tuple[int, int] = (15, 26),
        progress_bar_cmd=tqdm,
        output_type: Literal["quantized", "floatpoint"] = "quantized",
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        return_latents: bool = False,
        **kwargs,
    ):
        del end_image, denoising_strength, cfg_merge, switch_DiT_boundary
        self.eval()
        height, width, num_frames = self.check_resize_height_width(height, width, num_frames)
        self.scheduler.set_timesteps(num_inference_steps, device=self.device, shift=sigma_shift)

        z_dim = getattr(getattr(self.vae, "model", None), "z_dim", getattr(self.vae, "z_dim"))
        latent_shape = (
            1,
            z_dim,
            (num_frames - 1) // 4 + 1,
            height // self.vae.upsampling_factor,
            width // self.vae.upsampling_factor,
        )
        latents = self.generate_noise(latent_shape, seed=seed, rand_device=rand_device)

        if input_video is not None:
            input_latents = self.encode_video(
                input_video,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            latents = self.scheduler.add_noise(input_latents, latents, timestep=self.scheduler.timesteps[0])

        first_frame_latents = None
        if input_image is not None and self.dit.fuse_vae_embedding_in_latents:
            first_frame_latents = self.encode_fused_first_frame(
                input_image,
                height,
                width,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            latents[:, :, 0:1] = first_frame_latents

        y = self.build_image_condition(
            input_image,
            num_frames,
            height,
            width,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

        context_posi = self.encode_prompt(prompt)
        context_nega = self.encode_prompt(negative_prompt) if cfg_scale != 1.0 else None

        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred_posi = super().__call__(
                latents=latents,
                timestep=timestep,
                context=context_posi,
                y=y,
                use_gradient_checkpointing=use_gradient_checkpointing,
                use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                **kwargs,
            )
            if cfg_scale != 1.0:
                noise_pred_nega = super().__call__(
                    latents=latents,
                    timestep=timestep,
                    context=context_nega,
                    y=y,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                    **kwargs,
                )
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi
            latents = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], latents)
            if first_frame_latents is not None:
                latents[:, :, 0:1] = first_frame_latents

        if return_latents:
            return latents
        with self._maybe_grad(self.vae):
            videos = self.vae.decode(
                latents,
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
        if output_type == "floatpoint":
            return videos
        batch_videos = [self.vae_output_to_video(video) for video in videos]
        return batch_videos[0] if len(batch_videos) == 1 else batch_videos

    def __call__(self, *args, **kwargs):
        if self._is_forward_invocation(args, kwargs):
            return super().__call__(*args, **kwargs)
        return self.generate(*args, **kwargs)

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        control_latents=None,
        control_context_scale: float = 1.0,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
    ):
        dit = self.dit
        if dit.seperated_timestep and dit.fuse_vae_embedding_in_latents:
            timestep = torch.cat(
                [
                    torch.zeros(
                        (1, latents.shape[3] * latents.shape[4] // 4),
                        dtype=latents.dtype,
                        device=latents.device,
                    ),
                    torch.ones(
                        (latents.shape[2] - 1, latents.shape[3] * latents.shape[4] // 4),
                        dtype=latents.dtype,
                        device=latents.device,
                    )
                    * timestep,
                ]
            ).flatten()
            t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).unsqueeze(0))
            t_mod = dit.time_projection(t).unflatten(2, (6, dit.dim))
        else:
            t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(latents.dtype))
            t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))

        context = dit.text_embedding(context)
        x = latents
        if y is not None and dit.require_vae_embedding:
            x = torch.cat([x, y], dim=1)
        x = dit.patchify(x)
        f, h, w = x.shape[2:]
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        freqs = torch.cat(
            [
                dit.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
            ],
            dim=-1,
        ).reshape(f * h * w, 1, -1).to(x.device)

        for block in dit.blocks:
            x = gradient_checkpoint_forward(
                block,
                use_gradient_checkpointing,
                use_gradient_checkpointing_offload,
                x,
                context,
                t_mod,
                freqs,
            )

        x = dit.head(x, t)
        return dit.unpatchify(x, (f, h, w))

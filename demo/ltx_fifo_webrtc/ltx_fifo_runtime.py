from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from pathlib import Path
import math
import os
import subprocess
import threading
import uuid
from collections import deque
from typing import Iterable, Optional
import logging

import numpy as np

import torch

# Ensure local LTX-2 packages are importable without installation.
ROOT = Path(__file__).resolve().parents[2]
LTX_CORE = ROOT / "LTX-2" / "packages" / "ltx-core" / "src"
LTX_PIPELINES = ROOT / "LTX-2" / "packages" / "ltx-pipelines" / "src"
import sys

for _p in (LTX_CORE, LTX_PIPELINES):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from ltx_core.components.diffusion_steps import EulerDiffusionStep
from ltx_core.components.noisers import GaussianNoiser
from ltx_core.conditioning import VideoConditionByKeyframeIndex, VideoConditionByLatentIndex
from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
from ltx_core.model.upsampler import upsample_video
from ltx_core.model.transformer.modality import Modality
from ltx_core.model.video_vae import TilingConfig
from ltx_core.text_encoders.gemma import encode_text
from ltx_core.types import VideoLatentShape, VideoPixelShape
from ltx_pipelines.utils.constants import DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES
from ltx_pipelines.utils.helpers import modality_from_latent_state, post_process_latent, state_with_conditionings
from ltx_pipelines.utils.media_io import (
    load_image_conditioning,
    load_video_conditioning,
    normalize_latent,
    preprocess,
    resize_and_center_crop,
)
from ltx_pipelines.utils.model_ledger import ModelLedger
from ltx_pipelines.utils.types import PipelineComponents

logger = logging.getLogger("ltx_fifo_runtime")


def _as_lora_list(loras: list[tuple[str, float]]) -> list[LoraPathStrengthAndSDOps]:
    return [LoraPathStrengthAndSDOps(path, strength, LTXV_LORA_COMFY_RENAMING_MAP) for path, strength in loras]


@dataclass
class FifoConfig:
    checkpoint_path: str
    gemma_root: str
    spatial_upsampler_path: Optional[str]
    width: int = 1280
    height: int = 704
    fps: int = 15
    window_frames: int = 33  # FIFO queue length (must be 1 + 8*k for LTX VAE)
    step_frames: int = 8  # frames per partition (LVDM video_length)
    seed: int = 42
    fp8_transformer: bool = True
    use_two_stage: bool = True
    use_distilled_schedule: bool = True
    stage1_sigmas: Optional[list[float]] = None
    stage2_sigmas: Optional[list[float]] = None
    loras: list[tuple[str, float]] = None
    tiling_config: Optional[TilingConfig] = None
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    denoiser_enabled: bool = False
    denoiser_bin: Optional[str] = None
    denoiser_amount: float = 0.95
    denoiser_fast: int = 1
    denoiser_radius: int = 5
    denoiser_tmp_dir: Optional[str] = None
    prompt_boost_frames: int = 16
    debug_input_dump_dir: Optional[str] = None
    debug_input_every: int = 1
    fifo_inner_steps: int = 1
    fifo_last_frame_conditioning: bool = True
    fifo_image_strength_scale: float = 0.5
    fifo_image_strength_cap: float = 0.6
    fifo_conditioning_crf: int = 0
    fifo_last_frames: int = 2
    fifo_conditioning_source: str = "latent"  # "latent" or "frames"
    fifo_tail_noise_scale: float = 1.0
    fifo_tail_init_from_last: bool = True
    fifo_strength_auto: bool = True
    fifo_strength_scale_min: float = 0.2
    fifo_strength_scale_max: float = 0.6
    fifo_strength_scale_step: float = 0.02
    fifo_strength_target_diff: float = 6.0
    fifo_strength_diff_tolerance: float = 2.0
    fifo_strength_downsample: int = 4
    fifo_refresh_every: int = 0
    fifo_refresh_noise_scale: float = 0.0
    fifo_anchor_enabled: bool = False
    fifo_anchor_strength: float = 1.0
    fifo_anchor_latent_idx: int = 0
    debug_fifo_cond_dump_dir: Optional[str] = None
    debug_fifo_cond_every: int = 1


@dataclass
class ControlState:
    prompt: str = "a slow cinematic pan over a misty forest, soft light, realistic"
    mode: str = "t2v"  # t2v, i2v, t+vref, i+vref
    image_path: Optional[str] = None
    video_ref_path: Optional[str] = None
    image_strength: float = 0.8
    video_strength: float = 0.6
    reset: bool = False


class LtxFifoRuntime:
    def __init__(self, config: FifoConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.dtype = config.dtype
        if self.device.type == "cpu":
            self.config.fp8_transformer = False
        self._control = ControlState()
        self._control_lock = asyncio.Lock()
        self._compute_lock = threading.Lock()
        self._need_bootstrap = True
        self._subscribers: set[asyncio.Queue] = set()
        self._stop = asyncio.Event()
        self._last_prompt = ""
        self._video_context = None
        self._cached_image_conditionings_stage1 = None
        self._cached_image_conditionings_stage2 = None
        self._cached_video_conditionings_stage1 = None
        self._cached_video_conditionings_stage2 = None
        self._noise_generator = torch.Generator(device=self.device).manual_seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.config.seed)
        self._stepper = EulerDiffusionStep()
        self._sigma_schedule_stage1 = None
        self._sigma_schedule_stage2 = None
        self._positions = None
        self._tokens_per_frame = None
        self._num_partitions = None
        self._latent_step_frames = None
        self._latent_num_partitions = None
        self._pending_denoised_first = None
        self._denoiser_bin = self._resolve_denoiser_bin()
        self._denoiser_tmp_dir = self._resolve_denoiser_tmp_dir()
        self._frame_count = 0
        self._frame_buffer = deque()
        self._prompt_boost_pending = False
        self._prompt_boost_frames = max(0, int(self.config.prompt_boost_frames))
        self._fifo_inner_steps = max(1, int(self.config.fifo_inner_steps))
        self._chunk_counter = 0
        self._fifo_strength_scale = float(self.config.fifo_image_strength_scale)
        self._fifo_strength_prev_frame: Optional[np.ndarray] = None
        self._fifo_anchor_latent: Optional[torch.Tensor] = None
        self._debug_input_dump_dir = None
        if self.config.debug_input_dump_dir:
            self._debug_input_dump_dir = os.path.abspath(self.config.debug_input_dump_dir)
            os.makedirs(self._debug_input_dump_dir, exist_ok=True)
        self._warned_video_fifo_conditioning = False
        self._warned_image_fifo_conditioning = False
        self._fifo_dynamic_image_conditionings = None
        self._debug_fifo_cond_dump_dir = None
        if self.config.debug_fifo_cond_dump_dir:
            self._debug_fifo_cond_dump_dir = os.path.abspath(self.config.debug_fifo_cond_dump_dir)
            os.makedirs(self._debug_fifo_cond_dump_dir, exist_ok=True)

        torch.set_grad_enabled(False)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

        self._load_models()

    def _load_models(self) -> None:
        loras = _as_lora_list(self.config.loras or [])
        self.model_ledger = ModelLedger(
            dtype=self.dtype,
            device=self.device,
            checkpoint_path=self.config.checkpoint_path,
            spatial_upsampler_path=self.config.spatial_upsampler_path,
            gemma_root_path=self.config.gemma_root,
            loras=loras,
            fp8transformer=self.config.fp8_transformer,
        )
        self.components = PipelineComponents(dtype=self.dtype, device=self.device)

        if self.config.use_two_stage and not self.config.spatial_upsampler_path:
            self.config.use_two_stage = False

        if (self.config.window_frames - 1) % self.components.video_scale_factors.time != 0:
            raise ValueError("window_frames must be 1 + 8*k to align with LTX VAE temporal stride.")
        if self.config.step_frames <= 0:
            raise ValueError("step_frames must be > 0.")
        self._num_partitions = math.ceil(self.config.window_frames / self.config.step_frames)
        if self.config.use_two_stage:
            if self.config.height % 64 != 0 or self.config.width % 64 != 0:
                raise ValueError("Two-stage mode requires height/width divisible by 64.")
        else:
            if self.config.height % 32 != 0 or self.config.width % 32 != 0:
                raise ValueError("One-stage mode requires height/width divisible by 32.")

        self.text_encoder = self.model_ledger.text_encoder()
        self.transformer = self.model_ledger.transformer()
        self.video_encoder = self.model_ledger.video_encoder()
        self.video_decoder = self.model_ledger.video_decoder()
        self.spatial_upsampler = None
        if self.config.use_two_stage and self.config.spatial_upsampler_path:
            self.spatial_upsampler = self.model_ledger.spatial_upsampler()

    def _clear_frame_state(self) -> None:
        self._frame_buffer.clear()
        self._pending_denoised_first = None
        self._prompt_boost_pending = False
        self._fifo_dynamic_image_conditionings = None
        self._fifo_strength_prev_frame = None
        self._fifo_strength_scale = float(self.config.fifo_image_strength_scale)
        self._fifo_anchor_latent = None

    def _frame_mean_abs_diff(self, a: np.ndarray, b: np.ndarray, downsample: int) -> Optional[float]:
        if a is None or b is None:
            return None
        if a.shape != b.shape:
            logger.debug("FIFO strength diff skipped (shape mismatch %s vs %s)", a.shape, b.shape)
            return None
        if downsample > 1:
            a = a[::downsample, ::downsample]
            b = b[::downsample, ::downsample]
        a = a.astype(np.float32, copy=False)
        b = b.astype(np.float32, copy=False)
        return float(np.mean(np.abs(a - b)))

    def _update_fifo_strength_scale(self, first_frame: np.ndarray) -> None:
        if not self.config.fifo_strength_auto:
            return
        prev = self._fifo_strength_prev_frame
        if prev is None or first_frame is None:
            return
        downsample = max(1, int(self.config.fifo_strength_downsample))
        diff = self._frame_mean_abs_diff(prev, first_frame, downsample)
        if diff is None:
            return
        target = float(self.config.fifo_strength_target_diff)
        tol = float(self.config.fifo_strength_diff_tolerance)
        step = float(self.config.fifo_strength_scale_step)
        min_scale = float(self.config.fifo_strength_scale_min)
        max_scale = float(self.config.fifo_strength_scale_max)
        old_scale = self._fifo_strength_scale
        new_scale = old_scale
        if diff > target + tol:
            new_scale = min(old_scale + step, max_scale)
        elif diff < target - tol:
            new_scale = max(old_scale - step, min_scale)
        new_scale = max(min(new_scale, max_scale), min_scale)
        if new_scale != old_scale:
            self._fifo_strength_scale = new_scale
            logger.info(
                "FIFO strength auto: diff=%.2f target=%.2f±%.2f scale=%.3f->%.3f",
                diff,
                target,
                tol,
                old_scale,
                new_scale,
            )

    def _init_fifo_anchor(self) -> None:
        if not self.config.fifo_anchor_enabled:
            return
        if self._fifo_anchor_latent is not None:
            return
        if not hasattr(self, "_latent_shape") or self._latent is None:
            return
        idx = int(self.config.fifo_anchor_latent_idx)
        idx = max(0, min(idx, self._latent_shape.frames - 1))
        self._fifo_anchor_latent = self._latent[:, :, idx : idx + 1].detach().clone()
        logger.info("FIFO anchor set (latent_idx=%d)", idx)

    def _apply_fifo_anchor(self) -> None:
        if not self.config.fifo_anchor_enabled:
            return
        if self._fifo_anchor_latent is None:
            self._init_fifo_anchor()
        if self._fifo_anchor_latent is None:
            return
        idx = int(self.config.fifo_anchor_latent_idx)
        idx = max(0, min(idx, self._latent_shape.frames - 1))
        anchor = self._fifo_anchor_latent
        if anchor.shape != self._latent[:, :, idx : idx + 1].shape:
            self._fifo_anchor_latent = self._latent[:, :, idx : idx + 1].detach().clone()
            logger.info("FIFO anchor reset (latent_idx=%d)", idx)
            return
        strength = float(self.config.fifo_anchor_strength)
        strength = max(0.0, min(1.0, strength))
        current = self._latent[:, :, idx : idx + 1]
        self._latent[:, :, idx : idx + 1] = current * (1.0 - strength) + anchor * strength

    def _maybe_refresh_tail(self, tail_latent_frames: int) -> None:
        every = int(self.config.fifo_refresh_every)
        scale = float(self.config.fifo_refresh_noise_scale)
        if every <= 0 or scale <= 0.0 or tail_latent_frames <= 0:
            return
        if self._chunk_counter == 0 or (self._chunk_counter % every) != 0:
            return
        tail = self._latent[:, :, -tail_latent_frames:]
        tail.add_(torch.randn_like(tail, generator=self._noise_generator) * scale)
        logger.info(
            "FIFO refresh noise applied (every=%d, scale=%.3f, tail_latent_frames=%d)",
            every,
            scale,
            tail_latent_frames,
        )

    def _fifo_image_conditionings(self) -> list[VideoConditionByLatentIndex]:
        if not self.config.fifo_last_frame_conditioning:
            return []
        if self._fifo_dynamic_image_conditionings is not None:
            return list(self._fifo_dynamic_image_conditionings)
        # Fallback to explicit image conditioning (if provided) until the first chunk produces frames.
        if self._control.mode in ("i2v", "i+vref"):
            if self.config.use_two_stage and self.spatial_upsampler is not None:
                return list(self._cached_image_conditionings_stage2 or [])
            return list(self._cached_image_conditionings_stage1 or [])
        return []

    def _encode_frame_conditioning(
        self, frame: np.ndarray, strength: float, stage2: bool, latent_idx: int, crf: int
    ) -> VideoConditionByLatentIndex:
        scale = 1 if (stage2 or not self.config.use_two_stage) else 2
        image = frame
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        # Apply same preprocessing as file-based conditioning (optional compression artifacts).
        image = preprocess(image=image, crf=crf)
        image = torch.tensor(image, dtype=torch.float32, device=self.device)
        image = resize_and_center_crop(image, self.config.height // scale, self.config.width // scale)
        image = normalize_latent(image, self.device, self.dtype)
        encoded_image = self.video_encoder(image)
        return VideoConditionByLatentIndex(encoded_image, strength=strength, latent_idx=latent_idx)

    def _encode_frames_conditioning(
        self, frames: list[np.ndarray], strength: float, stage2: bool, latent_idx: int, crf: int
    ) -> VideoConditionByLatentIndex:
        if not frames:
            raise ValueError("No frames provided for conditioning.")
        latents = []
        for frame in frames:
            latents.append(
                self._encode_frame_conditioning(
                    frame=frame,
                    strength=1.0,  # apply strength after averaging
                    stage2=stage2,
                    latent_idx=latent_idx,
                    crf=crf,
                ).latent
            )
        stacked = torch.stack(latents, dim=0)
        mean_latent = stacked.mean(dim=0)
        return VideoConditionByLatentIndex(mean_latent, strength=strength, latent_idx=latent_idx)

    def _resolve_denoiser_bin(self) -> Optional[str]:
        if not self.config.denoiser_enabled:
            return None
        if self.config.denoiser_bin:
            return self.config.denoiser_bin
        candidate = ROOT / "test_denoiser" / "denoiser_fast"
        return str(candidate) if candidate.exists() else None

    def _resolve_denoiser_tmp_dir(self) -> str:
        if self.config.denoiser_tmp_dir:
            return self.config.denoiser_tmp_dir
        if os.path.isdir("/dev/shm"):
            return "/dev/shm"
        return "/tmp"

    def _write_png(self, path: str, frame: np.ndarray) -> None:
        try:
            import imageio.v2 as imageio

            imageio.imwrite(path, frame)
        except Exception:
            from PIL import Image

            Image.fromarray(frame).save(path)

    def _read_png(self, path: str) -> np.ndarray:
        try:
            import imageio.v2 as imageio

            return imageio.imread(path)
        except Exception:
            from PIL import Image

            return np.array(Image.open(path))

    def _denoise_frame_blocking(self, guide: np.ndarray, frame: np.ndarray) -> np.ndarray:
        if not self._denoiser_bin:
            return frame
        token = uuid.uuid4().hex
        base = os.path.join(self._denoiser_tmp_dir, f"denoise_{token}")
        guide_path = f"{base}_guide.png"
        frame_path = f"{base}_noisy.png"
        out_path = f"{base}_out.png"
        self._write_png(guide_path, guide)
        self._write_png(frame_path, frame)
        cmd = [
            self._denoiser_bin,
            guide_path,
            frame_path,
            out_path,
            "--amount",
            str(self.config.denoiser_amount),
            "--fast",
            str(self.config.denoiser_fast),
            "--radius",
            str(self.config.denoiser_radius),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            denoised = self._read_png(out_path)
        except Exception:
            denoised = frame
        finally:
            for p in (guide_path, frame_path, out_path):
                try:
                    os.remove(p)
                except OSError:
                    pass
        return denoised
    def subscribe(self, maxsize: int = 60) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subscribers.discard(q)

    async def update_control(self, payload: dict) -> None:
        async with self._control_lock:
            current_prompt = self._control.prompt
            current_mode = self._control.mode
            current_image_path = self._control.image_path
            current_video_path = self._control.video_ref_path
            current_image_strength = self._control.image_strength
            current_video_strength = self._control.video_strength

        desired_prompt = payload.get("prompt", current_prompt)
        if desired_prompt is not None:
            desired_prompt = str(desired_prompt).strip() or current_prompt
        desired_mode = payload.get("mode", current_mode)
        desired_image_path = payload.get("image_path", current_image_path)
        desired_video_path = payload.get("video_ref_path", current_video_path)
        desired_image_strength = float(payload.get("image_strength", current_image_strength))
        desired_video_strength = float(payload.get("video_strength", current_video_strength))
        desired_reset = bool(payload.get("reset", False))

        if desired_mode in ("t2v", "t+vref"):
            desired_image_path = None
        if desired_mode in ("t2v", "i2v"):
            desired_video_path = None

        prompt_changed = desired_prompt != current_prompt
        image_changed = (
            desired_image_path != current_image_path
            or desired_image_strength != current_image_strength
            or desired_mode != current_mode
        )
        video_changed = (
            desired_video_path != current_video_path
            or desired_video_strength != current_video_strength
            or desired_mode != current_mode
        )

        new_video_context = None
        if prompt_changed:
            new_video_context = await asyncio.to_thread(self._compute_with_lock, self._encode_prompt, desired_prompt)

        new_image_stage1 = None
        new_image_stage2 = None
        if desired_image_path and desired_mode in ("i2v", "i+vref") and image_changed:
            new_image_stage1 = await asyncio.to_thread(
                self._compute_with_lock, self._encode_image_conditioning, desired_image_path, desired_image_strength, False
            )
            new_image_stage2 = await asyncio.to_thread(
                self._compute_with_lock, self._encode_image_conditioning, desired_image_path, desired_image_strength, True
            )

        new_video_stage1 = None
        new_video_stage2 = None
        if desired_video_path and desired_mode in ("t+vref", "i+vref") and video_changed:
            new_video_stage1 = await asyncio.to_thread(
                self._compute_with_lock, self._encode_video_conditioning, desired_video_path, desired_video_strength, False
            )
            new_video_stage2 = await asyncio.to_thread(
                self._compute_with_lock, self._encode_video_conditioning, desired_video_path, desired_video_strength, True
            )

        async with self._control_lock:
            self._control.prompt = desired_prompt
            self._control.mode = desired_mode
            self._control.image_path = desired_image_path
            self._control.video_ref_path = desired_video_path
            self._control.image_strength = desired_image_strength
            self._control.video_strength = desired_video_strength
            self._control.reset = desired_reset
            if desired_reset:
                self._need_bootstrap = True
                self._clear_frame_state()

            if prompt_changed and new_video_context is not None:
                self._video_context = new_video_context
                self._last_prompt = desired_prompt
                self._clear_frame_state()
                self._prompt_boost_pending = True
                logger.info("Prompt updated (len=%d): %s", len(desired_prompt), desired_prompt)

            if desired_image_path and desired_mode in ("i2v", "i+vref"):
                if new_image_stage1 is not None and new_image_stage2 is not None:
                    self._cached_image_conditionings_stage1 = new_image_stage1
                    self._cached_image_conditionings_stage2 = new_image_stage2
                    self._need_bootstrap = True
                    self._clear_frame_state()
            else:
                self._cached_image_conditionings_stage1 = None
                self._cached_image_conditionings_stage2 = None
                self._fifo_dynamic_image_conditionings = None

            if desired_video_path and desired_mode in ("t+vref", "i+vref"):
                if new_video_stage1 is not None and new_video_stage2 is not None:
                    self._cached_video_conditionings_stage1 = new_video_stage1
                    self._cached_video_conditionings_stage2 = new_video_stage2
                    self._clear_frame_state()
            else:
                self._cached_video_conditionings_stage1 = None
                self._cached_video_conditionings_stage2 = None

    def _compute_with_lock(self, func, *args, **kwargs):
        with self._compute_lock, torch.inference_mode():
            return func(*args, **kwargs)

    def _encode_prompt(self, prompt: str):
        context = encode_text(self.text_encoder, prompts=[prompt])[0]
        video_context, _audio_context = context
        return video_context

    def _encode_image_conditioning(self, image_path: str, strength: float, stage2: bool):
        scale = 1 if (stage2 or not self.config.use_two_stage) else 2
        with torch.inference_mode():
            image = load_image_conditioning(
                image_path=image_path,
                height=self.config.height // scale,
                width=self.config.width // scale,
                dtype=self.dtype,
                device=self.device,
            )
            encoded_image = self.video_encoder(image)
        return [VideoConditionByLatentIndex(encoded_image, strength=strength, latent_idx=0)]

    def _encode_video_conditioning(self, video_path: str, strength: float, stage2: bool):
        scale = 1 if (stage2 or not self.config.use_two_stage) else 2
        with torch.inference_mode():
            video = load_video_conditioning(
                video_path=video_path,
                height=self.config.height // scale,
                width=self.config.width // scale,
                frame_cap=self.config.window_frames,
                dtype=self.dtype,
                device=self.device,
            )
            encoded_video = self.video_encoder(video)
        return [VideoConditionByKeyframeIndex(keyframes=encoded_video, frame_idx=0, strength=strength)]

    def _sigmas(self) -> torch.Tensor:
        if self.config.stage1_sigmas:
            return torch.tensor(self.config.stage1_sigmas, device=self.device, dtype=torch.float32)
        if self.config.use_distilled_schedule:
            return torch.tensor(DISTILLED_SIGMA_VALUES, device=self.device, dtype=torch.float32)
        return torch.tensor(DISTILLED_SIGMA_VALUES, device=self.device, dtype=torch.float32)

    def _sigmas_stage2(self) -> torch.Tensor:
        if self.config.stage2_sigmas:
            return torch.tensor(self.config.stage2_sigmas, device=self.device, dtype=torch.float32)
        return torch.tensor(STAGE_2_DISTILLED_SIGMA_VALUES, device=self.device, dtype=torch.float32)

    def _build_sigma_schedule(self, base_sigmas: torch.Tensor, length: int) -> torch.Tensor:
        # Interpolate base sigmas to length so oldest frames map to sigma=0.
        base = base_sigmas.detach().cpu().numpy()
        x_base = np.linspace(0.0, 1.0, num=base.shape[0])
        x_target = np.linspace(0.0, 1.0, num=length)
        interp = np.interp(x_target, x_base, base)
        return torch.tensor(interp, device=self.device, dtype=torch.float32)

    def _build_mask(self, latent_shape: VideoLatentShape, frame_start: int, frame_end: int) -> torch.Tensor:
        mask = torch.zeros(
            (latent_shape.batch, 1, latent_shape.frames, latent_shape.height, latent_shape.width),
            device=self.device,
            dtype=torch.float32,
        )
        mask[:, :, frame_start:frame_end] = 1.0
        return mask

    def _euler_video_loop(self, sigmas: torch.Tensor, video_state, stepper) -> torch.Tensor:
        for step_idx, _ in enumerate(sigmas[:-1]):
            sigma = sigmas[step_idx].to(video_state.latent.dtype)
            modality = modality_from_latent_state(video_state, self._video_context, sigma)
            denoised_video, _ = self.transformer(video=modality, audio=None, perturbations=None)
            denoised_video = post_process_latent(denoised_video, video_state.denoise_mask, video_state.clean_latent)
            video_state = replace(
                video_state, latent=stepper.step(video_state.latent, denoised_video, sigmas, step_idx)
            )
        return video_state

    def _fifo_partition_step(
        self,
        latent_tokens: torch.Tensor,
        positions: torch.Tensor,
        frame_start: int,
        frame_end: int,
        sigma_schedule: torch.Tensor,
        conditionings: Optional[list[VideoConditionByLatentIndex]] = None,
    ) -> torch.Tensor:
        # Build per-token sigma schedule for the partition.
        total_frames = self._latent_shape.frames
        tokens_per_frame = self._tokens_per_frame
        device = latent_tokens.device

        sigma_dtype = latent_tokens.dtype
        sigma_schedule = sigma_schedule.to(dtype=sigma_dtype)
        sigma_per_frame = torch.zeros(total_frames, device=device, dtype=sigma_dtype)
        sigma_next_per_frame = torch.zeros(total_frames, device=device, dtype=sigma_dtype)
        frame_indices = torch.arange(frame_start, frame_end, device=device)
        # Map newest frames to highest sigma, oldest to lowest.
        sigma_indices = (total_frames - 1) - frame_indices
        sigma_indices_next = torch.clamp(sigma_indices + 1, max=total_frames - 1)
        sigma_per_frame[frame_start:frame_end] = sigma_schedule[sigma_indices]
        sigma_next_per_frame[frame_start:frame_end] = sigma_schedule[sigma_indices_next]

        sigma_tokens = sigma_per_frame.repeat_interleave(tokens_per_frame).unsqueeze(0).unsqueeze(-1)
        sigma_next_tokens = sigma_next_per_frame.repeat_interleave(tokens_per_frame).unsqueeze(0).unsqueeze(-1)
        batch = latent_tokens.shape[0]
        if batch > 1:
            sigma_tokens = sigma_tokens.repeat(batch, 1, 1)
            sigma_next_tokens = sigma_next_tokens.repeat(batch, 1, 1)
        current = latent_tokens
        inner_steps = self._fifo_inner_steps
        for step in range(inner_steps):
            t0 = float(step) / float(inner_steps)
            t1 = float(step + 1) / float(inner_steps)
            sigma_step = sigma_tokens + (sigma_next_tokens - sigma_tokens) * t0
            sigma_next_step = sigma_tokens + (sigma_next_tokens - sigma_tokens) * t1

            base_mask = (sigma_step > 0).to(dtype=current.dtype)
            denoise_mask = base_mask
            state = replace(
                self._token_state,
                latent=current,
                clean_latent=current,
                denoise_mask=denoise_mask,
            )

            if conditionings:
                # Apply only the conditionings targeting this partition.
                filtered = []
                for cond in conditionings:
                    latent_idx = getattr(cond, "latent_idx", None)
                    if latent_idx is None or (frame_start <= latent_idx < frame_end):
                        filtered.append(cond)
                if filtered:
                    state = state_with_conditionings(state, filtered, self._video_tools)
                    # Do not let conditionings re-enable masked tokens outside the partition.
                    state = replace(state, denoise_mask=state.denoise_mask * base_mask)

            modality = Modality(
                latent=state.latent,
                timesteps=sigma_step * state.denoise_mask,
                positions=positions,
                context=self._video_context,
                enabled=True,
                context_mask=None,
            )

            denoised_video, _ = self.transformer(video=modality, audio=None, perturbations=None)
            denoised_video = post_process_latent(denoised_video, state.denoise_mask, state.clean_latent)

            dt = sigma_next_step - sigma_step
            safe_sigma = torch.where(sigma_step > 0, sigma_step, torch.ones_like(sigma_step))
            velocity = (current - denoised_video) / safe_sigma
            updated = current + velocity * dt
            current = torch.where(sigma_step > 0, updated, current)

        return current

    def _denoise_latent(
        self,
        latent: torch.Tensor,
        latent_shape: VideoLatentShape,
        tail_latent_frames: int,
        sigmas: torch.Tensor,
        stage: str,
    ):
        with torch.inference_mode():
            video_tools = self._video_tools
            state = video_tools.create_initial_state(self.device, self.dtype, initial_latent=latent)
            mask = self._build_mask(latent_shape, latent_shape.frames - tail_latent_frames, latent_shape.frames)
            mask = video_tools.patchifier.patchify(mask).to(dtype=self.dtype)
            state = replace(state, denoise_mask=mask)

            conditionings = []
            if stage == "stage2":
                if self._cached_video_conditionings_stage2:
                    conditionings.extend(self._cached_video_conditionings_stage2)
                if self._cached_image_conditionings_stage2 and self._need_bootstrap:
                    conditionings.extend(self._cached_image_conditionings_stage2)
            else:
                if self._cached_video_conditionings_stage1:
                    conditionings.extend(self._cached_video_conditionings_stage1)
                if self._cached_image_conditionings_stage1 and self._need_bootstrap:
                    conditionings.extend(self._cached_image_conditionings_stage1)
            if conditionings:
                state = state_with_conditionings(state, conditionings, video_tools)

            noiser = GaussianNoiser(self._noise_generator)
            state = noiser(state, noise_scale=float(sigmas[0]))

            state = self._euler_video_loop(sigmas, state, self._stepper)
            state = video_tools.clear_conditioning(state)
            state = video_tools.unpatchify(state)
            return state.latent

    def _decode_first_frames(self, latent: torch.Tensor, num_frames: int) -> list[torch.Tensor]:
        frames_chunks = []
        for chunk in self._decode_video(latent):
            frames_chunks.append(chunk)
        if not frames_chunks:
            return []
        frames = torch.cat(frames_chunks, dim=0)
        frames = frames[:num_frames]
        return [frame.cpu() for frame in frames]

    def _decode_video(self, latent: torch.Tensor) -> Iterable[torch.Tensor]:
        from ltx_core.model.video_vae import decode_video as vae_decode_video

        for chunk in vae_decode_video(latent, self.video_decoder, self.config.tiling_config, None):
            yield chunk

    def _bootstrap(self) -> None:
        logger.info(
            "Bootstrap: starting (window_frames=%d, step_frames=%d, two_stage=%s)",
            self.config.window_frames,
            self.config.step_frames,
            self.config.use_two_stage,
        )
        with torch.inference_mode():
            window_shape = VideoPixelShape(
                batch=1,
                frames=self.config.window_frames,
                width=self.config.width // (2 if self.config.use_two_stage else 1),
                height=self.config.height // (2 if self.config.use_two_stage else 1),
                fps=float(self.config.fps),
            )
            latent_shape = VideoLatentShape.from_pixel_shape(
                window_shape,
                latent_channels=self.components.video_latent_channels,
                scale_factors=self.components.video_scale_factors,
            )
            self._video_tools = self._make_video_tools(latent_shape)
            # Build sigma schedules in latent frame space.
            self._sigma_schedule_stage1 = self._build_sigma_schedule(self._sigmas(), latent_shape.frames)
            self._sigma_schedule_stage2 = self._build_sigma_schedule(self._sigmas_stage2(), latent_shape.frames)
            sigmas = self._sigmas()

            latent = torch.zeros(
                (latent_shape.batch, latent_shape.channels, latent_shape.frames, latent_shape.height, latent_shape.width),
                device=self.device,
                dtype=self.dtype,
            )
            latent = self._denoise_latent(
                latent, latent_shape, tail_latent_frames=latent_shape.frames, sigmas=sigmas, stage="stage1"
            )

            if self.config.use_two_stage and self.spatial_upsampler is not None:
                latent = upsample_video(
                    latent=latent[:1], video_encoder=self.video_encoder, upsampler=self.spatial_upsampler
                )
                latent_shape = VideoLatentShape.from_pixel_shape(
                    VideoPixelShape(
                        batch=1,
                        frames=self.config.window_frames,
                        width=self.config.width,
                        height=self.config.height,
                        fps=float(self.config.fps),
                    ),
                    latent_channels=self.components.video_latent_channels,
                    scale_factors=self.components.video_scale_factors,
                )
                self._video_tools = self._make_video_tools(latent_shape)
                # Rebuild stage2 schedule for new latent frame count.
                self._sigma_schedule_stage2 = self._build_sigma_schedule(self._sigmas_stage2(), latent_shape.frames)
                sigmas = self._sigmas_stage2()
                latent = self._denoise_latent(
                    latent, latent_shape, tail_latent_frames=latent_shape.frames, sigmas=sigmas, stage="stage2"
                )

            self._latent = latent
            self._latent_shape = latent_shape
            self._token_state = self._video_tools.create_initial_state(self.device, self.dtype, initial_latent=latent)
            self._positions = self._token_state.positions
            self._tokens_per_frame = latent_shape.height * latent_shape.width
            # Convert step_frames (pixel domain) to latent frames using VAE temporal stride.
            stride_t = self.components.video_scale_factors.time
            self._latent_step_frames = max(1, math.ceil(self.config.step_frames / stride_t))
            self._latent_num_partitions = math.ceil(latent_shape.frames / self._latent_step_frames)
            self._need_bootstrap = False
            self._init_fifo_anchor()
        logger.info("Bootstrap: done (latent shape=%s)", tuple(self._latent.shape))

    def _make_video_tools(self, latent_shape: VideoLatentShape):
        from ltx_core.tools import VideoLatentTools

        return VideoLatentTools(self.components.video_patchifier, latent_shape, fps=float(self.config.fps))

    def _shift_latent(self, tail_latent_frames: int) -> None:
        if tail_latent_frames <= 0:
            return
        self._latent[:, :, :-tail_latent_frames] = self._latent[:, :, tail_latent_frames:].clone()
        tail = self._latent[:, :, -tail_latent_frames:]
        scale = float(self.config.fifo_tail_noise_scale)
        if self.config.fifo_tail_init_from_last and self._latent.shape[2] > tail_latent_frames:
            last = self._latent[:, :, -tail_latent_frames - 1 : -tail_latent_frames]
            tail_init = last.repeat(1, 1, tail_latent_frames, 1, 1)
        else:
            tail_init = torch.zeros_like(tail)
        tail.copy_(tail_init + torch.randn_like(tail, generator=self._noise_generator) * scale)

    def _compute_next_frame(self) -> Optional[np.ndarray]:
        with self._compute_lock, torch.inference_mode():
            if self._need_bootstrap:
                self._bootstrap()

            if self._frame_buffer:
                frame_out = self._frame_buffer.popleft()
                if frame_out is not None:
                    self._frame_count += 1
                    if self._frame_count <= 10 or self._frame_count % 60 == 0:
                        try:
                            logger.info(
                                "Frame %d ready (min=%d max=%d mean=%.2f)",
                                self._frame_count,
                                int(frame_out.min()),
                                int(frame_out.max()),
                                float(frame_out.mean()),
                            )
                            if not np.isfinite(frame_out).all():
                                logger.warning("Frame %d contains NaN/Inf", self._frame_count)
                        except Exception:
                            logger.info("Frame %d ready", self._frame_count)
                return frame_out

            sigma_schedule = self._sigma_schedule_stage2 if self.config.use_two_stage else self._sigma_schedule_stage1

            stride_t = self.components.video_scale_factors.time
            tail_latent_frames = self._latent_step_frames or max(1, math.ceil(self.config.step_frames / stride_t))
            frames_per_chunk = self.config.step_frames
            if frames_per_chunk % stride_t != 0:
                frames_per_chunk = tail_latent_frames * stride_t
                logger.warning(
                    "step_frames=%d is not divisible by temporal stride=%d; using frames_per_chunk=%d",
                    self.config.step_frames,
                    stride_t,
                    frames_per_chunk,
                )

            fifo_conditionings = self._fifo_image_conditionings()
            if self.config.fifo_last_frame_conditioning:
                if not fifo_conditionings and not self._warned_image_fifo_conditioning:
                    logger.warning(
                        "FIFO image conditioning not ready (mode=%s, strength=%.3f). "
                        "Will update after first chunk.",
                        self._control.mode,
                        float(self._control.image_strength),
                    )
                    self._warned_image_fifo_conditioning = True
            if not fifo_conditionings and self._control.mode in ("t+vref", "i+vref"):
                if not self._warned_video_fifo_conditioning:
                    logger.warning(
                        "Video reference conditioning is only applied during bootstrap in FIFO mode."
                    )
                    self._warned_video_fifo_conditioning = True

            if self._prompt_boost_pending and self._prompt_boost_frames > 0:
                boost_latent_frames = min(
                    self._latent_shape.frames,
                    max(1, math.ceil(self._prompt_boost_frames / stride_t)),
                )
                self._latent[:, :, -boost_latent_frames:] = torch.randn_like(
                    self._latent[:, :, -boost_latent_frames:], generator=self._noise_generator
                )
                self._prompt_boost_pending = False
                logger.info("Prompt boost: re-noised last %d latent frames", boost_latent_frames)

            if self._debug_input_dump_dir and self._chunk_counter % max(1, self.config.debug_input_every) == 0:
                try:
                    debug_frames = self._decode_first_frames(self._latent, 1)
                    if debug_frames:
                        debug_frame = debug_frames[0]
                        if hasattr(debug_frame, "numpy"):
                            debug_frame = debug_frame.numpy()
                        out_path = os.path.join(
                            self._debug_input_dump_dir, f"input_chunk_{self._chunk_counter:06d}.png"
                        )
                        self._write_png(out_path, debug_frame)
                        prompt_path = os.path.join(
                            self._debug_input_dump_dir, f"input_chunk_{self._chunk_counter:06d}.txt"
                        )
                        with open(prompt_path, "w", encoding="utf-8") as handle:
                            handle.write(self._last_prompt or "")
                        logger.info("Debug input dump: %s", out_path)
                except Exception:
                    logger.exception("Debug input dump failed")

            # Patchify once per iteration.
            token_state = self._video_tools.create_initial_state(
                self.device, self.dtype, initial_latent=self._latent
            )
            latent_tokens = token_state.latent
            positions = token_state.positions

            latent_frames = self._latent_shape.frames
            step_latent = self._latent_step_frames or max(
                1, math.ceil(self.config.step_frames / self.components.video_scale_factors.time)
            )
            num_partitions = self._latent_num_partitions or math.ceil(latent_frames / step_latent)

            for rank in reversed(range(num_partitions)):
                start_idx = rank * step_latent
                if start_idx >= latent_frames:
                    continue
                end_idx = min(start_idx + step_latent, latent_frames)
                latent_tokens = self._fifo_partition_step(
                    latent_tokens=latent_tokens,
                    positions=positions,
                    frame_start=start_idx,
                    frame_end=end_idx,
                    sigma_schedule=sigma_schedule,
                    conditionings=fifo_conditionings,
                )

            # Unpatchify back to latent grid.
            self._latent = self.components.video_patchifier.unpatchify(latent_tokens, self._latent_shape)
            self._apply_fifo_anchor()

            # Decode and buffer the next chunk (FIFO output).
            frames = self._decode_first_frames(self._latent, frames_per_chunk)
            if frames:
                frames_np = []
                for frame in frames:
                    if hasattr(frame, "numpy"):
                        frame = frame.numpy()
                    frames_np.append(frame)

                if self.config.denoiser_enabled:
                    if self._pending_denoised_first is not None:
                        frames_np[0] = self._pending_denoised_first
                        self._pending_denoised_first = None
                    if len(frames_np) >= 1:
                        self._pending_denoised_first = self._denoise_frame_blocking(
                            frames_np[0], frames_np[-1]
                        )

                if self.config.fifo_last_frame_conditioning:
                    if frames_np:
                        self._update_fifo_strength_scale(frames_np[0])
                    cond_frame = frames_np[-1]
                    if self.config.denoiser_enabled and self._pending_denoised_first is not None:
                        cond_frame = self._pending_denoised_first
                    try:
                        raw_strength = float(self._control.image_strength)
                        scale = float(self._fifo_strength_scale)
                        strength = min(
                            raw_strength * scale,
                            float(self.config.fifo_image_strength_cap),
                        )
                        next_latent_idx = min(tail_latent_frames, self._latent_shape.frames - 1)
                        source = self.config.fifo_conditioning_source
                        if source == "latent":
                            src_latent_frames = max(1, int(math.ceil(self.config.fifo_last_frames / stride_t)))
                            src_latent_frames = min(src_latent_frames, self._latent_shape.frames)
                            # Use the head of the window (last frames of previous chunk in FIFO order).
                            src = self._latent[:, :, :src_latent_frames].mean(dim=2, keepdim=True)
                            self._fifo_dynamic_image_conditionings = [
                                VideoConditionByLatentIndex(src, strength=strength, latent_idx=next_latent_idx)
                            ]
                            frames_for_cond = []
                        else:
                            last_n = max(1, int(self.config.fifo_last_frames))
                            frames_for_cond = frames_np[-last_n:] if len(frames_np) >= last_n else frames_np
                            self._fifo_dynamic_image_conditionings = [
                                self._encode_frames_conditioning(
                                    frames_for_cond,
                                    strength=strength,
                                    stage2=self.config.use_two_stage and self.spatial_upsampler is not None,
                                    latent_idx=next_latent_idx,
                                    crf=int(self.config.fifo_conditioning_crf),
                                )
                            ]
                        if self._debug_fifo_cond_dump_dir and (
                            self._chunk_counter % max(1, self.config.debug_fifo_cond_every) == 0
                        ):
                            for idx, frame in enumerate(frames_for_cond):
                                out_path = os.path.join(
                                    self._debug_fifo_cond_dump_dir,
                                    f"fifo_cond_chunk_{self._chunk_counter:06d}_{idx}.png",
                                )
                                self._write_png(out_path, frame)
                        if sigma_schedule is not None:
                            sigma_idx = (self._latent_shape.frames - 1) - next_latent_idx
                            try:
                                sigma_val = float(sigma_schedule[sigma_idx])
                            except Exception:
                                sigma_val = float("nan")
                        else:
                            sigma_val = float("nan")
                        logger.info(
                            "FIFO image conditioning updated (source=%s, latent_idx=%d, strength=%.3f, raw=%.3f, scale=%.3f, sigma=%.3f, frames=%d)",
                            source,
                            next_latent_idx,
                            strength,
                            raw_strength,
                            scale,
                            sigma_val,
                            len(frames_for_cond),
                        )
                        self._fifo_strength_prev_frame = cond_frame
                    except Exception:
                        logger.exception("Failed to update FIFO image conditioning from last frame")

                self._frame_buffer.extend(frames_np)
                self._chunk_counter += 1

            # Shift by one frame and inject noise at the tail.
            self._shift_latent(tail_latent_frames)
            self._maybe_refresh_tail(tail_latent_frames)
            if self._frame_buffer:
                frame_out = self._frame_buffer.popleft()
                if frame_out is not None:
                    self._frame_count += 1
                    if self._frame_count <= 10 or self._frame_count % 60 == 0:
                        try:
                            logger.info(
                                "Frame %d ready (min=%d max=%d mean=%.2f)",
                                self._frame_count,
                                int(frame_out.min()),
                                int(frame_out.max()),
                                float(frame_out.mean()),
                            )
                            if not np.isfinite(frame_out).all():
                                logger.warning("Frame %d contains NaN/Inf", self._frame_count)
                        except Exception:
                            logger.info("Frame %d ready", self._frame_count)
                return frame_out
            return None

    async def run(self) -> None:
        if self._video_context is None:
            logger.info("Encoding initial prompt")
            self._video_context = await asyncio.to_thread(
                self._compute_with_lock, self._encode_prompt, self._control.prompt
            )
            self._last_prompt = self._control.prompt

        while not self._stop.is_set():
            try:
                frame = await asyncio.to_thread(self._compute_next_frame)
            except Exception:
                logger.exception("Runtime compute failed")
                await asyncio.sleep(1)
                continue
            if frame is not None:
                for q in list(self._subscribers):
                    if q.full():
                        try:
                            q.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    q.put_nowait(frame)
            await asyncio.sleep(0)

    def stop(self) -> None:
        self._stop.set()

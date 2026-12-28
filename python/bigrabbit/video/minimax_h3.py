"""MiniMax-H3 text to video with stereo sound on one GPU.

Encode, denoise and decode run one after another with optional transformer reuse.
The 50-layer text encoder and the 50-block denoiser stream their layers from pinned
host memory; everything else is loaded to the GPU once.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch import nn
from transformers import Qwen2TokenizerFast, Qwen3VLConfig, Qwen3VLTextModel

from .inputs import load_reference
from .pipeline import VideoPipeline
from .pixels import normalize_rgb
from .weights import STREAMED_WEIGHTS, VAE_WEIGHTS, check_weights, load_text_encoder, require_file

COMPONENTS = ("tokenizer", "text_encoder", "transformer", "scheduler", "audio_scheduler", "vae", "audio_vae")
# The denoiser is trained on the text encoder's hidden state after layer 50, before the final norm.
ENCODER_LAYERS = 50
ENCODER_PREFIX = "model.language_model."
HEIGHT, WIDTH, FRAMES, FPS = 480, 864, 124, 24


class MiniMaxH3(VideoPipeline):
    modalities = ("video", "audio")
    sigma_offset = 0
    vae_dtype = torch.bfloat16
    defaults = (WIDTH, HEIGHT, FRAMES, FPS)

    @staticmethod
    def matches(root: Path) -> bool:
        manifest = root / "modular_model_index.json"
        return manifest.is_file() and (
            json.loads(manifest.read_text(encoding="utf-8")).get("_class_name") == "MiniMaxH3ModularPipeline"
        )

    @staticmethod
    def validate_shape(width, height, frames):
        if width % 32 or height % 32 or frames % 17 != 5 or not 120 <= frames <= 360:
            raise ValueError("H3 needs width and height divisible by 32 and 17n+5 frames between 120 and 360")

    @classmethod
    def validate_files(cls, root: Path):
        missing = [name for name in COMPONENTS if not (root / name).is_dir()]
        if missing:
            raise FileNotFoundError(f"{root} lacks MiniMax-H3 components: {', '.join(missing)}")
        # A tokenizer directory without its vocabulary still loads and encodes the prompt to nothing.
        tokenizer = root / "tokenizer"
        if not (tokenizer / "tokenizer.json").is_file() and not all(
            (tokenizer / name).is_file() for name in ("vocab.json", "merges.txt")
        ):
            raise FileNotFoundError(f"{tokenizer} is incomplete: needs tokenizer.json, or vocab.json and merges.txt")

        check_weights(root / "text_encoder", STREAMED_WEIGHTS)
        require_file(root / "audio_scheduler" / "scheduler_config.json")
        check_weights(root / "audio_vae", VAE_WEIGHTS)
        super().validate_files(root)

    preview_trim_interval = 20

    @staticmethod
    def load_preview_decoder(path):
        from bigrabbit.third_party.taehv import TinyDecoder

        return TinyDecoder(path, channels=24, patch=2)

    def preview_unpack(self):
        h, w = self.height // 32, self.width // 32

        def unpack(rows):
            patches = rows.view(-1, h, w, 24, 2, 2)
            return patches.permute(0, 3, 1, 4, 2, 5).reshape(-1, 24, h * 2, w * 2)

        return unpack

    @staticmethod
    def preview_observer(scheduler, run):
        if scheduler.config.stochastic_sampling or scheduler.config.euler_update_form == "velocity":
            raise ValueError("H3 preview requires Euler blend sampling")

        def observe(velocity, timestep, sample):
            def write(dst):
                sigma = 1 - torch.as_tensor(timestep, device=sample.device, dtype=sample.dtype)
                torch.mul(velocity, sigma.reshape(-1, 1), out=dst)
                dst.add_(sample)

            run.submit(sample, write)

        return observe

    def generate(self) -> Path | None:
        self.validate_shape(self.width, self.height, self.frames)
        prompt = self.conditioning()
        if prompt is None:
            return
        latents = self.stage("denoise", self.denoise, *prompt)
        del prompt
        if latents is None:
            return
        self.stage("decode", self.decode, *latents)
        return self.request.output

    def encode(self) -> tuple[torch.Tensor, torch.Tensor]:
        root, device = self.request.model, self.worker.device
        tokenizer = Qwen2TokenizerFast.from_pretrained(root / "tokenizer", local_files_only=True)
        ids = torch.tensor(tokenizer(self.request.prompt, add_special_tokens=False)["input_ids"])
        config = Qwen3VLConfig.from_pretrained(root / "text_encoder", local_files_only=True).text_config
        config.num_hidden_layers = ENCODER_LAYERS
        with init_empty_weights(include_buffers=False):
            encoder = Qwen3VLTextModel(config)
        self.active = encoder
        encoder.rotary_emb.to(device)
        encoder.norm = nn.Identity()
        load_text_encoder(encoder, "layers", root / "text_encoder", device, self.request.execution,
                          embedding="embed_tokens.weight", prefix=ENCODER_PREFIX)
        hidden = encoder(
            inputs_embeds=encoder.get_input_embeddings()(ids[None]),
            attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=device),
            use_cache=False,
        ).last_hidden_state
        return hidden, torch.ones(len(ids), dtype=torch.long)

    @staticmethod
    def checkpoint_bound(width, height, frames, prompt):
        # Packed FP32 samples and a conservative byte-level token bound for Qwen.
        video = 24 * ((frames - 5) // 17 * 5 + 2) * (height // 16) * (width // 16)
        audio = 2 * 32 * round(frames / 24 * 40)
        return 4 * (video + audio) + 2 * 5120 * len(prompt.encode())

    @staticmethod
    def checkpoint_state(state, prompt_embeds):
        return dict(prompt=(prompt_embeds,), video=state.latents, audio=state.audio_latents)

    def _denoise_steps(self, prompt_embeds):
        from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3DenoiseStep
        from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3CoreDenoiseStep

        steps = MiniMaxH3CoreDenoiseStep()
        if not self.control:
            return steps
        after_update = self.after_update
        start = self.control.submitted

        class ControlledLoop(MiniMaxH3DenoiseStep):
            def __call__(self, components, state):
                if components.scheduler.config.stochastic_sampling or components.audio_scheduler.config.stochastic_sampling:
                    raise ValueError("Interactive H3 requires deterministic schedulers")
                if start:
                    components.scheduler.set_begin_index(start)
                    components.audio_scheduler.set_begin_index(start)
                return super().__call__(components, state)

            def get_block_state(self, state):
                block = super().get_block_state(state)
                if start:
                    block.timesteps = block.timesteps[start:]
                return block

            def loop_step(self, components, state, i, t):
                # A logical update includes both video and audio.
                result = super().loop_step(components, state, i=start + i, t=t)
                after_update(result[1], prompt_embeds)
                return result

        steps.sub_blocks["denoise"] = ControlledLoop()
        return steps

    def denoise(self, prompt_embeds: torch.Tensor, text_token_tags: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        # Diffusers models import FlashInfer when it is installed, and that import initializes
        # CUDA; import them only after the worker has bound the GPU.
        from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel

        root = self.request.model
        dit = self.transformer(MiniMaxH3Transformer3DModel, "transformer_blocks", recapture_after_first=True)
        pipe = self._denoise_steps(prompt_embeds).init_pipeline(str(root))
        noise = {}
        if self.restored:
            text_token_tags = torch.ones(prompt_embeds.shape[1], dtype=torch.long)
            video = self.preview_unpack()(self.restored.pop("video")).transpose(0, 1)[None]
            audio = self.restored.pop("audio").reshape(pipe.audio_channels, -1, pipe.audio_latent_channels)
            noise = {"latents": video, "audio_latents": audio.transpose(1, 2)}
        elif self.request.noise_file:
            from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
                audio_latent_num_frames, video_latent_num_frames,
            )

            frames = video_latent_num_frames(self.frames, pipe.vae_frames_per_chunk, pipe.vae_latents_per_chunk)
            ratio = pipe.vae_spatial_compression_ratio
            arrays = load_reference(self.request.noise_file, {
                "video": (1, pipe.vae_latent_channels, frames, self.height // ratio, self.width // ratio),
                "audio": (pipe.audio_channels * audio_latent_num_frames(self.frames), pipe.audio_latent_channels),
            }, metrics=self.metrics, digest_key="noise_sha256")
            # The sampler draws packed rows, but the pipeline takes channel-first audio.
            audio = arrays["audio"].reshape(pipe.audio_channels, -1, pipe.audio_latent_channels)
            noise = {"latents": arrays["video"], "audio_latents": audio.transpose(1, 2)}
        pipe.update_components(transformer=dit, **{
            name: self.scheduler(MiniMaxH3Scheduler.from_pretrained(str(root / name), local_files_only=True), modality)
            for name, modality in (("scheduler", "video"), ("audio_scheduler", "audio"))
        })
        self.active = pipe
        z = pipe(
            prompt_embeds=prompt_embeds, text_token_tags=text_token_tags,
            height=self.height, width=self.width, num_frames=self.frames, num_inference_steps=self.request.steps,
            generator=torch.Generator(device="cpu").manual_seed(self.request.seed),
            output=["latents", "audio_latents"], **noise,
        )
        return z["latents"], z["audio_latents"]

    def decode(self, latents: torch.Tensor, audio_latents: torch.Tensor) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        root, device = self.request.model, self.worker.device
        decode = _decode_steps().init_pipeline(str(root))
        self.active = decode
        decode.update_components(
            vae=AutoencoderKLMiniMaxH3.from_pretrained(
                str(root / "vae"), dtype=self.vae_dtype, local_files_only=True).to(device),
            audio_vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(
                str(root / "audio_vae"), dtype=self.vae_dtype, local_files_only=True).to(device),
        )
        out = decode(latents=latents, audio_latents=audio_latents, output_type="np",
                     output=["videos", "audio", "sampling_rate"])
        self.write(out["videos"][0], audio=out["audio"][0].cpu(), audio_sample_rate=out["sampling_rate"])


def _decode_steps():
    from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3VideoDecodeStep
    from diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3 import MiniMaxH3DecodeStep

    class VideoDecode(MiniMaxH3VideoDecodeStep):
        @torch.no_grad()
        def __call__(self, components, state):
            block = self.get_block_state(state)
            config = components.vae.config
            device = block.latents.device
            std = torch.tensor(config.latents_std, device=device).view(1, -1, 1, 1, 1)
            mean = torch.tensor(config.latents_mean, device=device).view(1, -1, 1, 1, 1)
            video = components.vae.decode(block.latents * std + mean, return_dict=False)[0]
            video = normalize_rgb(video, scale=components.pixel_std, bias=components.pixel_mean,
                                  dtype=torch.float32, consume=True)
            block.videos = components.video_processor.postprocess_video(video, output_type=block.output_type)
            self.set_block_state(state, block)
            return components, state

    # The stock video block normalizes before the processor sees the frames.
    steps = MiniMaxH3DecodeStep()
    steps.sub_blocks["video"] = VideoDecode()
    return steps

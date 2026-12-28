"""Wan2.1 text-to-video using the Diffusers scheduler, CFG loop and video processor."""

import json
from pathlib import Path

import torch

from .inputs import load_reference
from .pipeline import VideoPipeline
from .pixels import normalize_rgb
from .weights import check_weights, load_text_encoder, weight_path

TEXT_WEIGHTS = ("model.safetensors", "model.safetensors.index.json", "pytorch_model.bin", "pytorch_model.bin.index.json")


class Wan(VideoPipeline):
    sigma_offset = 1
    defaults = (832, 480, 81, 16)

    @staticmethod
    def matches(root: Path) -> bool:
        index = root / "model_index.json"
        if not index.is_file():
            return False
        metadata = json.loads(index.read_text(encoding="utf-8"))
        return (metadata.get("_class_name") == "WanPipeline"
                and metadata.get("transformer") == ["diffusers", "WanTransformer3DModel"]
                and not metadata.get("transformer_2")
                and metadata.get("scheduler") == ["diffusers", "UniPCMultistepScheduler"])

    @classmethod
    def validate_files(cls, root: Path):
        tokenizer = root / "tokenizer"
        if not any((tokenizer / name).is_file() for name in ("tokenizer.json", "spiece.model")):
            raise FileNotFoundError(f"{tokenizer} is incomplete: needs tokenizer.json or spiece.model")
        if not (tokenizer / "tokenizer.json").is_file():
            # A SentencePiece-only snapshot needs optional conversion dependencies.
            cls._tokenizer(root)
        check_weights(root / "text_encoder", TEXT_WEIGHTS)
        super().validate_files(root)

    @staticmethod
    def validate_shape(width, height, frames):
        if width % 16 or height % 16 or (frames - 1) % 4:
            raise ValueError("Wan requires width and height divisible by 16 and 4n+1 frames")

    preview_trim_interval = None

    @staticmethod
    def load_preview_decoder(path):
        from bigrabbit.third_party.taehv import TinyDecoder

        return TinyDecoder(path, channels=16, patch=1)

    @staticmethod
    def preview_unpack():
        return lambda x: x[0].transpose(0, 1)

    @staticmethod
    def preview_observer(scheduler, run):
        if not scheduler.predict_x0:
            raise ValueError("Wan preview requires UniPC clean predictions")

        def observe(model_output, timestep, sample):
            prediction = scheduler.model_outputs[-1]
            run.submit(prediction, lambda dst: dst.copy_(prediction))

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
        self.stage("decode", self.decode, latents)
        return self.request.output

    @staticmethod
    def streamed_text_encoder(folder, device):
        path = weight_path(folder, TEXT_WEIGHTS)
        if ".safetensors" not in path.suffixes:
            return None

        from accelerate import init_empty_weights
        from transformers import UMT5Config, UMT5EncoderModel

        config = UMT5Config.from_pretrained(folder, local_files_only=True)
        with init_empty_weights(include_buffers=False):
            encoder = UMT5EncoderModel(config)
        # UMT5 uses the same table for shared and encoder.embed_tokens.
        load_text_encoder(encoder, "encoder.block", path, device, "streamed-disk", embedding="shared.weight")
        return encoder

    def encode(self):
        from diffusers import WanPipeline
        from transformers import UMT5EncoderModel

        root, device = self.request.model, self.worker.device
        tokenizer = self._tokenizer(root)
        folder = root / "text_encoder"
        encoder = self.streamed_text_encoder(folder, device) if self.request.execution == "streamed-disk" else None
        stream = encoder is not None
        if not stream:
            encoder = UMT5EncoderModel.from_pretrained(folder, dtype=torch.bfloat16, local_files_only=True).to(device)
        self.active = WanPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, scheduler=None)
        if stream:
            # Encode both CFG branches in one pass over the checkpoint.
            embeds, _ = self.active.encode_prompt(prompt=[self.request.prompt, ""], device=device,
                                                  max_sequence_length=512, do_classifier_free_guidance=False)
            return embeds.chunk(2)
        return self.active.encode_prompt(prompt=self.request.prompt, negative_prompt="", device=device,
                                         max_sequence_length=512, do_classifier_free_guidance=True)

    @staticmethod
    def _tokenizer(root):
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)

    @staticmethod
    def checkpoint_bound(width, height, frames, prompt):
        # Four FP32 samples (current, last and two UniPC outputs), two BF16 prompts.
        return 4 * 4 * 16 * ((frames - 1) // 4 + 1) * (width // 8) * (height // 8) + (8 << 20) + 1024

    @staticmethod
    def checkpoint_state(latents, prompt, scheduler):
        fields = ("model_outputs", "timestep_list", "last_sample", "this_order", "lower_order_nums")
        history = {key: getattr(scheduler, key) for key in fields}
        return dict(prompt=prompt, latents=latents, history=history)

    @staticmethod
    def resume_scheduler(start, history):
        from diffusers import UniPCMultistepScheduler

        class ResumedUniPC(UniPCMultistepScheduler):
            # WanPipeline reads the remaining grid, then calls set_begin_index.
            # UniPC needs the full grid for its lower-order final updates.
            def set_timesteps(self, *args, **kwargs):
                super().set_timesteps(*args, **kwargs)
                self.full_grid = self.timesteps
                self.timesteps = self.full_grid[start:]

            def set_begin_index(self, begin_index=0):
                self.timesteps = self.full_grid
                super().set_begin_index(start)
                for key, value in history.items():
                    setattr(self, key, value)

        return ResumedUniPC

    def denoise(self, positive, negative):
        from diffusers import UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel

        root = self.request.model
        dit = self.transformer(WanTransformer3DModel, "blocks")
        cls = UniPCMultistepScheduler
        if self.restored:
            cls = self.resume_scheduler(self.control.submitted, self.restored.pop("history"))
        scheduler = cls.from_pretrained(root / "scheduler", local_files_only=True)
        self.active = WanPipeline(tokenizer=None, text_encoder=None, vae=None,
                                  scheduler=self.scheduler(scheduler), transformer=dit)
        latents = None
        if self.restored:
            latents = self.restored.pop("latents")
        elif self.request.noise_file:
            scale = self.active.vae_scale_factor_spatial
            frames = (self.frames - 1) // self.active.vae_scale_factor_temporal + 1
            shape = (1, dit.config.in_channels, frames, self.height // scale, self.width // scale)
            latents = load_reference(
                self.request.noise_file, {"video": shape}, metrics=self.metrics, digest_key="noise_sha256",
            )["video"]

        def step_end(pipe, index, timestep, values):
            self.after_update(values["latents"], (positive, negative), scheduler)
            return values

        return self.active(
            callback_on_step_end=step_end if self.control else None,
            prompt_embeds=positive, negative_prompt_embeds=negative, guidance_scale=5.0,
            width=self.width, height=self.height, num_frames=self.frames,
            num_inference_steps=self.request.steps,
            generator=torch.Generator(device="cpu").manual_seed(self.request.seed),
            output_type="latent", latents=latents,
        ).frames

    def decode(self, latents):
        from diffusers import AutoencoderKLWan
        from diffusers.video_processor import VideoProcessor

        vae = AutoencoderKLWan.from_pretrained(
            self.request.model / "vae", torch_dtype=self.vae_dtype, local_files_only=True
        ).to(self.worker.device)
        self.active = vae
        vae.enable_tiling()
        shape = (1, vae.config.z_dim, 1, 1, 1)
        mean = latents.new_tensor(vae.config.latents_mean).view(shape)
        inv_std = 1.0 / latents.new_tensor(vae.config.latents_std).view(shape)
        video = vae.decode((latents / inv_std + mean).to(self.vae_dtype), return_dict=False)[0]
        video = normalize_rgb(video, scale=0.5, bias=0.5, consume=True)
        processor = VideoProcessor(vae_scale_factor=8, do_normalize=False)
        frames = processor.postprocess_video(video, output_type="np")[0]
        self.write(frames)

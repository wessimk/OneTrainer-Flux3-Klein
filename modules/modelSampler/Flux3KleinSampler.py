from secrets import randbits

import torch

from modules.modelSampler.BaseModelSampler import BaseModelSampler, ModelSamplerOutput
from modules.util import factory
from modules.util.enum.FileType import FileType
from modules.util.enum.ModelType import ModelType
from scripts.flux3_edit import megapixels, resize_image


@factory.register(BaseModelSampler, ModelType.FLUX_3_KLEIN)
class Flux3KleinSampler(BaseModelSampler):
    def __init__(self, train_device, temp_device, model, model_type):
        super().__init__(train_device, temp_device)
        self.model = model

    def _create_pipeline(self):
        from diffusers.modular_pipelines import Flux3AutoBlocks
        from diffusers.modular_pipelines.flux3.modular_pipeline import Flux3ModularPipeline

        model, device = self.model, self.train_device

        class SamplingBlocks(Flux3AutoBlocks):
            def __call__(self, pipeline, state):
                for name, block in self.sub_blocks.items():
                    if name == "text_encoder":
                        model.materialize_only("text_encoder")
                    elif name == "denoise":
                        model.materialize_only("transformer")
                    elif name == "decode" or (name == "vae_encoder" and state.get("image") is not None):
                        model.materialize_only("vae")
                    pipeline, state = block(pipeline, state)
                return pipeline, state

        class SamplingPipeline(Flux3ModularPipeline):
            @property
            def _execution_device(self):
                # The first registered component can be offloaded during later stages.
                return device

        blocks = SamplingBlocks()
        blocks.sub_blocks.pop("prompt_upsampler")
        pipeline = SamplingPipeline(blocks=blocks)
        pipeline.update_components(
            transformer=model.transformer, text_encoder=model.text_encoder,
            tokenizer=model.processor, vae=model.vae,
        )
        pipeline.load_components(names=["scheduler", "guider", "image_processor"])
        return pipeline

    @torch.no_grad()
    def sample(self, sample_config, destination, image_format, video_format, audio_format,
               on_sample=lambda _: None, on_update_progress=lambda _, __: None):
        from diffusers.utils import load_image

        cfg = sample_config
        inputs = {}
        if cfg.image_edit_conditioning:
            reference = cfg.image_edit_input.strip()
            if not reference:
                raise ValueError("Choose an input image or turn off image edit conditioning.")
            image = load_image(reference)
            if cfg.total_pixel_resize_mp is not None:
                image = resize_image(image, megapixels(str(cfg.total_pixel_resize_mp)))
                inputs.update(height=image.height, width=image.width)
            inputs["image"] = image
        else:
            inputs.update(height=cfg.height, width=cfg.width)

        pipeline = self._create_pipeline()
        pipeline.guider = pipeline.guider.new(guidance_scale=cfg.cfg_scale)

        on_update_progress(0, cfg.diffusion_steps)
        vae = self.model.vae
        was_tiled = vae.use_tiling
        vae.enable_tiling()
        try:
            result = pipeline(
                prompt=cfg.prompt, negative_prompt=cfg.negative_prompt,
                generator=torch.Generator().manual_seed(randbits(63) if cfg.random_seed else cfg.seed),
                num_inference_steps=cfg.diffusion_steps, output="images",
                **inputs,
            )[0]
        finally:
            if not was_tiled:
                vae.disable_tiling()
            self.model.evict()

        output = ModelSamplerOutput(FileType.IMAGE, result)
        self.save_sampler_output(output, destination, image_format, video_format, audio_format)
        on_sample(output)
        on_update_progress(cfg.diffusion_steps, cfg.diffusion_steps)

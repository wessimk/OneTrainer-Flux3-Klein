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

        self.model.materialize("transformer", "text_encoder", "vae")
        pipeline = self.model.create_pipeline(use_prompt_upsampler=False)
        pipeline.load_components(names=["scheduler", "guider", "image_processor"])
        pipeline.guider = pipeline.guider.new(guidance_scale=cfg.cfg_scale)

        on_update_progress(0, cfg.diffusion_steps)
        result = pipeline(
            prompt=cfg.prompt, negative_prompt=cfg.negative_prompt,
            generator=torch.Generator().manual_seed(randbits(63) if cfg.random_seed else cfg.seed),
            num_inference_steps=cfg.diffusion_steps, output="images",
            **inputs,
        )[0]
        output = ModelSamplerOutput(FileType.IMAGE, result)
        self.save_sampler_output(output, destination, image_format, video_format, audio_format)
        on_sample(output)
        on_update_progress(cfg.diffusion_steps, cfg.diffusion_steps)

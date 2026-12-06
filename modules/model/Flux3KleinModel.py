import torch

from modules.model.Flux2Model import Flux2Model

FLUX3_TEXT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
FLUX3_FLOW_SHIFT = 6.93


class Flux3KleinModel(Flux2Model):
    def fusion_groups(self):
        return None

    def diffusers_to_original(self):
        return None

    def calculate_timestep_shift(self, latent_height, latent_width):
        return FLUX3_FLOW_SHIFT

    def encode_text(
        self, train_device, batch_size=1, rand=None, text=None, tokens=None, tokens_mask=None,
        text_encoder_sequence_length=None, text_encoder_dropout_probability=None, text_encoder_output=None,
    ):
        dropout_mask, tokens, tokens_mask = self._prepare_caption_dropout(
            "text_encoder", text_encoder_dropout_probability, rand, text_encoder_output, tokens, tokens_mask,
        )
        if text_encoder_output is None:
            with self.text_encoder_autocast_context:
                position_ids = torch.arange(tokens.shape[-1], device=tokens.device)[None].masked_fill(tokens_mask == 0, 1)
                encoded = self.text_encoder(
                    input_ids=tokens, attention_mask=tokens_mask, position_ids=position_ids,
                    output_hidden_states=True, use_cache=False,
                )
                text_encoder_output = torch.cat([encoded.hidden_states[k] for k in FLUX3_TEXT_LAYERS], dim=-1)
        output, = self._apply_caption_dropout("text_encoder", dropout_mask, text_encoder_output)
        return output

    def predict_flow(self, latent_input, text_encoder_output, timestep, sigma, config):
        dtype = self.train_dtype.torch_dtype()
        image_ids = self.prepare_latent_image_ids(latent_input)[0].float()
        image_ids[:, 1:3] *= 0.5
        return self.transformer(
            hidden_states=self.pack_latents(latent_input).to(dtype=dtype),
            encoder_hidden_states=text_encoder_output.to(dtype=dtype),
            timestep=sigma.flatten().expand(latent_input.shape[0]),
            img_ids=image_ids,
            txt_ids=self.prepare_text_ids(text_encoder_output)[0].float(),
        ).sample

    def create_pipeline(self, use_prompt_upsampler=True):
        from diffusers import ModularPipeline

        if use_prompt_upsampler:
            pipeline = ModularPipeline.from_pretrained(self.pipeline_source)
        else:
            from diffusers.modular_pipelines import Flux3AutoBlocks

            blocks = Flux3AutoBlocks()
            blocks.sub_blocks.pop("prompt_upsampler")
            pipeline = blocks.init_pipeline()
        pipeline.update_components(
            transformer=self.transformer, text_encoder=self.text_encoder,
            tokenizer=self.processor, vae=self.vae,
        )
        return pipeline

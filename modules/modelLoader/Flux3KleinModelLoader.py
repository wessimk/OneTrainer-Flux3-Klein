from modules.model.Flux3KleinModel import FLUX3_FLOW_SHIFT, Flux3KleinModel
from modules.modelLoader.Flux2ModelLoader import Flux2LoRALoader
from modules.modelLoader.GenericFineTuneModelLoader import make_fine_tune_model_loader
from modules.modelLoader.GenericLoRAModelLoader import make_lora_model_loader
from modules.modelLoader.mixin.HFModelLoaderMixin import HFModelLoaderMixin
from modules.util.enum.ModelType import ModelType


class Flux3KleinModelLoader(HFModelLoaderMixin):
    def load(self, model, model_type, model_names, weight_dtypes, quantization, stream_from_disk=False):
        from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux3Transformer2DModel, ModularPipeline
        from transformers import Qwen3VLForConditionalGeneration

        source = model_names.base_model
        model.pipeline_source = source
        model.transformer, model.materialize_fn["transformer"] = self._load_transformer(
            Flux3Transformer2DModel, weight_dtypes, source, model_names.transformer_model,
            quantization, config=source, stream_from_disk=stream_from_disk,
        )
        if model.transformer.config.flow_map:
            raise ValueError("Fine Tune and LoRA require the FLUX.3 Klein Base checkpoint.")
        pipeline = ModularPipeline.from_pretrained(source)
        pipeline.load_components(names=["tokenizer"])
        model.processor = pipeline.tokenizer
        model.tokenizer = model.processor.tokenizer
        if model.processor.chat_template is not None:
            model.tokenizer.chat_template = model.processor.chat_template
        model.tokenizer.padding_side = "right"
        model.text_encoder, model.materialize_fn["text_encoder"] = self._load_text_encoder(
            Qwen3VLForConditionalGeneration, weight_dtypes.text_encoder,
            weight_dtypes.fallback_train_dtype, source, "text_encoder", stream_from_disk=stream_from_disk,
        )
        model.vae = self._load_vae(
            AutoencoderKLFlux2, weight_dtypes.vae, weight_dtypes.train_dtype, source, model_names.vae_model,
        )
        model.noise_scheduler = FlowMatchEulerDiscreteScheduler(shift=FLUX3_FLOW_SHIFT, use_dynamic_shifting=False)


Flux3KleinFineTuneModelLoader = make_fine_tune_model_loader(
    model_spec_map={ModelType.FLUX_3_KLEIN: "resources/sd_model_spec/flux_3_klein.json"},
    model_class=Flux3KleinModel, model_loader_class=Flux3KleinModelLoader, embedding_loader_class=None,
)
Flux3KleinLoRAModelLoader = make_lora_model_loader(
    model_spec_map={ModelType.FLUX_3_KLEIN: "resources/sd_model_spec/flux_3_klein-lora.json"},
    model_class=Flux3KleinModel, model_loader_class=Flux3KleinModelLoader,
    lora_loader_class=Flux2LoRALoader, embedding_loader_class=None,
)

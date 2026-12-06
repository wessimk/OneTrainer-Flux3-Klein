import copy

import torch

from modules.model.Flux3KleinModel import Flux3KleinModel
from modules.modelSaver.flux2.Flux2LoRASaver import Flux2LoRASaver
from modules.modelSaver.GenericFineTuneModelSaver import make_fine_tune_model_saver
from modules.modelSaver.GenericLoRAModelSaver import make_lora_model_saver
from modules.util.enum.ModelFormat import ModelFormat
from modules.util.enum.ModelType import ModelType


class Flux3KleinModelSaver:
    def save(self, model, output_model_format, output_model_destination, dtype):
        if output_model_format not in (ModelFormat.INTERNAL, ModelFormat.DIFFUSERS):
            raise ValueError(f"Unsupported FLUX.3 checkpoint format: {output_model_format}")

        for part in model.model_type.model_parts():
            model._move_part(part, torch.device("cpu"))
        pipeline = model.create_pipeline()
        if dtype is not None and dtype != model.transformer.dtype:
            transformer = copy.deepcopy(model.transformer).to(dtype=dtype)
            pipeline.update_components(transformer=transformer)
        # Save live components, including the updated transformer. The unloaded
        # prompt upsampler keeps its original Hub location in the modular index.
        pipeline.save_pretrained(output_model_destination, overwrite_modular_index=True)


Flux3KleinFineTuneModelSaver = make_fine_tune_model_saver(
    ModelType.FLUX_3_KLEIN, model_class=Flux3KleinModel,
    model_saver_class=Flux3KleinModelSaver, embedding_saver_class=None,
)
Flux3KleinLoRAModelSaver = make_lora_model_saver(
    ModelType.FLUX_3_KLEIN, model_class=Flux3KleinModel,
    lora_saver_class=Flux2LoRASaver, embedding_saver_class=None,
)

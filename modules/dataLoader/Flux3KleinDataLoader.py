import torch

from mgds.PipelineModule import PipelineModule
from mgds.pipelineModuleTypes.RandomAccessPipelineModule import RandomAccessPipelineModule
from mgds.pipelineModules.Tokenize import Tokenize

from modules.dataLoader.BaseDataLoader import BaseDataLoader
from modules.dataLoader.Flux2BaseDataLoader import Flux2BaseDataLoader
from modules.model.Flux2Model import qwen3_format_input
from modules.util import factory
from modules.util.enum.ModelType import ModelType


class EncodeFlux3Text(PipelineModule, RandomAccessPipelineModule):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def length(self):
        return self._get_previous_length("tokens")

    def get_inputs(self):
        return ["tokens", "tokens_mask"]

    def get_outputs(self):
        return ["text_encoder_hidden_state"]

    @torch.no_grad()
    def get_item(self, variation, index, requested_name=None):
        tokens, mask = (
            self._get_previous_item(variation, name, index).unsqueeze(0)
            for name in self.get_inputs()
        )
        encoded = self.model.encode_text(tokens.device, tokens=tokens, tokens_mask=mask)
        return {"text_encoder_hidden_state": encoded.squeeze(0)}


@factory.register(BaseDataLoader, ModelType.FLUX_3_KLEIN)
class Flux3KleinDataLoader(Flux2BaseDataLoader):
    def _prompt_modules(self, config, model):
        return Tokenize(
            in_name="prompt", tokens_out_name="tokens", mask_out_name="tokens_mask",
            tokenizer=model.tokenizer, max_token_length=config.text_encoder_sequence_length or 160,
            apply_chat_template=qwen3_format_input, apply_chat_template_kwargs={"add_generation_prompt": True},
        ), EncodeFlux3Text(model)

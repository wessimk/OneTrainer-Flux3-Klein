import copy
import os
import subprocess
import sys
from pathlib import Path
from secrets import randbits
from uuid import uuid4

from modules.model.BaseModel import BaseModel
from modules.modelSampler.BaseModelSampler import (
    BaseModelSampler,
    ModelSamplerOutput,
)
from modules.util import create, huggingface_util
from modules.util.callbacks.TrainCallbacks import TrainCallbacks
from modules.util.commands.TrainCommands import TrainCommands
from modules.util.compile_util import init_compile
from modules.util.config.SampleConfig import SampleConfig
from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.EMAMode import EMAMode
from modules.util.enum.FileType import FileType
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.time_util import get_string_timestamp

from scripts.flux3_edit import MODEL

import torch

from PIL import Image


class SampleWindowController:
    def __init__(
            self,
            train_config: TrainConfig,
            use_external_model: bool,
            callbacks: TrainCallbacks | None = None,
            commands: TrainCommands | None = None,
    ):
        self.current_train_config = train_config
        self.use_external_model = use_external_model
        self.callbacks = callbacks
        self.commands = commands

        if not use_external_model:
            self.initial_train_config = TrainConfig.default_values().from_dict(train_config.to_dict())
            # remove some settings to speed up model loading for sampling
            self.initial_train_config.optimizer.optimizer = None
            self.initial_train_config.ema = EMAMode.OFF
            for part in self.initial_train_config.model_part_configs():
                part.train = False
                part.gradient_checkpointing = False
                part.activation_offloading = False
        else:
            self.initial_train_config = None

        #TODO why is there a current_train_config and an initial_train_config?
        #current_train_config doesn't seem to ever change

        # get model specific defaults
        model_type = train_config.model_type
        self.sample = SampleConfig.default_values(model_type)

        if not use_external_model:
            self.model = None
            self.model_sampler = None

    def get_model_type(self):
        return (self.initial_train_config or self.current_train_config).model_type

    def load_model(self) -> BaseModel:
        huggingface_util.configure_hub(
            self.initial_train_config.secrets.huggingface_token,
            offline_mode=self.initial_train_config.offline_mode,
            cache_dir=self.initial_train_config.huggingface_cache_dir,
        )

        model_loader = create.create_model_loader(
            model_type=self.initial_train_config.model_type,
            training_method=self.initial_train_config.training_method,
        )

        model_setup = create.create_model_setup(
            model_type=self.initial_train_config.model_type,
            train_device=torch.device(self.initial_train_config.train_device),
            temp_device=torch.device(self.initial_train_config.temp_device),
            training_method=self.initial_train_config.training_method,
        )

        model_names = self.initial_train_config.model_names()
        if self.initial_train_config.continue_last_backup:
            last_backup_path = self.initial_train_config.get_last_backup_path()

            if last_backup_path:
                if self.initial_train_config.training_method == TrainingMethod.LORA:
                    model_names.lora = last_backup_path
                elif self.initial_train_config.training_method == TrainingMethod.EMBEDDING:
                    model_names.embedding.model_name = last_backup_path
                else:  # fine-tunes
                    model_names.base_model = last_backup_path
                    # drop submodule overrides so the backup is loaded in full
                    model_names.clear_overrides()

                print(f"Loading from backup '{last_backup_path}'...")
            else:
                print("No backup found, loading without backup...")

        if self.initial_train_config.quantization.cache_dir is None:
            self.initial_train_config.quantization.cache_dir = self.initial_train_config.cache_dir + "/quantization"
            os.makedirs(self.initial_train_config.quantization.cache_dir, exist_ok=True)

        model = model_loader.load(
            model_type=self.initial_train_config.model_type,
            model_names=model_names,
            weight_dtypes=self.initial_train_config.weight_dtypes(),
            quantization=self.initial_train_config.quantization,
            stream_from_disk=self.initial_train_config.stream_from_disk,
            cache_in_ram=self.initial_train_config.cache_in_ram(),
        )
        model.train_config = self.initial_train_config

        model_setup.setup_optimizations(model, self.initial_train_config)
        model_setup.setup_train_device(model, self.initial_train_config)
        model_setup.setup_model(model, self.initial_train_config)

        return model

    def create_sampler(self, model: BaseModel) -> BaseModelSampler:
        return create.create_model_sampler(
            train_device=torch.device(self.initial_train_config.train_device),
            temp_device=torch.device(self.initial_train_config.temp_device),
            model=model,
            model_type=self.initial_train_config.model_type,
            training_method=self.initial_train_config.training_method,
        )

    def do_sample(self, on_sample, on_update_progress):
        sample = copy.copy(self.sample)

        if self.get_model_type().is_flux_3_klein() and not self.use_external_model:
            self.sample_flux3(sample, on_sample, on_update_progress)
            return

        if self.commands:
            self.commands.sample_custom(sample)
        else:
            if self.model is None:
                # lazy initialization
                self.model = self.load_model()
                self.model_sampler = self.create_sampler(self.model)

            init_compile()

            sample.from_train_config(self.current_train_config)

            sample_dir = os.path.join(
                self.initial_train_config.workspace_dir,
                "samples",
                "custom",
            )

            progress = self.model.train_progress
            sample_path = os.path.join(
                sample_dir,
                f"{get_string_timestamp()}-training-sample-{progress.filename_string()}"
            )

            self.model.eval()

            try:
                self.model_sampler.sample(
                    sample_config=sample,
                    destination=sample_path,
                    image_format=self.current_train_config.sample_image_format,
                    video_format=self.current_train_config.sample_video_format,
                    audio_format=self.current_train_config.sample_audio_format,
                    on_sample=on_sample,
                    on_update_progress=on_update_progress,
                )
            finally:
                # the sampler materializes parts on demand; release VRAM now that this
                # standalone sample window is idle again
                self.model.evict()

    def sample_flux3(self, sample, on_sample, on_update_progress):
        config = self.initial_train_config
        repo = Path(__file__).resolve().parents[2]
        host = sample.inference_ssh_host.strip()
        if config.cloud.enabled and not host:
            raise ValueError("Enter a Cloud SSH host in the sampling settings.")

        executable = "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
        python = Path(sys.executable) if host else repo / ".venv-flux3" / executable
        if not python.is_file():
            raise ValueError("Set up .venv-flux3 (see docs/Flux3ImageEditing.md) or enter a Cloud SSH host.")

        reference = sample.image_edit_input.strip()
        if sample.image_edit_conditioning and not reference:
            raise ValueError("Choose an input image or turn off image edit conditioning.")
        if not sample.prompt.strip():
            raise ValueError("Enter a prompt.")

        image_format = config.sample_image_format
        filename = f"{get_string_timestamp()}-flux3-{uuid4().hex[:8]}{image_format.extension()}"
        output = (Path(config.workspace_dir) / "samples" / "custom" / filename).resolve()
        seed = randbits(63) if sample.random_seed else sample.seed
        command = [
            str(python), str(repo / "scripts/flux3_edit.py"), "--prompt", sample.prompt,
            "--output", str(output), "--seed", str(seed), "--steps", str(sample.diffusion_steps),
            "--model", config.base_model_name.strip() or MODEL,
        ]
        if sample.image_edit_conditioning:
            command.extend(["--image", reference])
            if sample.total_pixel_resize_mp is not None:
                command.extend(["--total-pixel-resize-mp", str(sample.total_pixel_resize_mp)])
        else:
            command.append("--text-to-image")
        if sample.inference_cpu_offload:
            command.append("--cpu-offload")
        if host:
            command.extend(["--ssh", host, "--remote-repo", config.cloud.onetrainer_dir])

        env = os.environ.copy()
        if config.secrets.huggingface_token and not host:
            env["HF_TOKEN"] = config.secrets.huggingface_token
        if config.huggingface_cache_dir and not host:
            env["HF_HUB_CACHE"] = config.huggingface_cache_dir
        if config.offline_mode and not host:
            env["HF_HUB_OFFLINE"] = "1"
        on_update_progress(0, 1)
        result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip()[-2000:] or f"FLUX.3 exited with code {result.returncode}.")
        with Image.open(output) as image:
            on_sample(ModelSamplerOutput(FileType.IMAGE, image.copy()))
        on_update_progress(1, 1)

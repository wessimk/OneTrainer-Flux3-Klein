# FLUX.3 Image Klein editing on a cloud GPU

Clone this repository into the directory used by OneTrainer Cloud. For a fresh
cloud install, the default clone command already uses this repository. If an
existing cloud profile has a saved install command, use the clone command below
as its install command. OneTrainer uses an existing checkout when the configured
OneTrainer directory already exists.

```bash
git clone https://github.com/wessimk/OneTrainer-Flux3-Klein.git OneTrainer
cd OneTrainer
./install.sh
```

Run editing from a separate Python environment so OneTrainer's pinned training
dependencies can coexist with the newer Diffusers release. Use a CUDA-enabled
PyTorch wheel appropriate to your cloud GPU if your provider requires a
specific PyTorch build.

```bash
python3 -m venv .venv-flux3
source .venv-flux3/bin/activate
python -m pip install -r requirements-flux3-edit.txt
hf auth login
```

Accept the checkpoint terms on the [FLUX.3 Image Klein model page](https://huggingface.co/black-forest-labs/flux-3-image-klein)
using the same Hugging Face account.

```bash
python scripts/flux3_edit.py \
  --image input.png \
  --prompt "Turn the scene into a moonlit night while preserving the composition." \
  --output edits/moonlit.png
```

The default workflow is Diffusers' `image_conditioned` workflow with the
step-distilled checkpoint, its pretrained `FlowMatchEulerDiscreteScheduler`
configuration and 16 denoising steps. The prompt upsampler expands the edit
instruction. Repeat `--image` to supply multiple references and refer to them
in prompt order.

Diffusers reports approximately 39 GB of model weights in this configuration.
Allow extra VRAM for activations, or use `--cpu-offload` with sufficient host RAM
and GPU memory for the largest component. See the [Diffusers FLUX.3 guide](https://huggingface.co/docs/diffusers/v0.42.0/en/api/pipelines/flux3).

The editing command is an inference entry point on the cloud host. Use
OneTrainer's existing Cloud tab for its supported training models.

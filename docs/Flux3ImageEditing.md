# FLUX.3 Image Klein editing on a cloud GPU

Select **FLUX.3 Klein** and load the **Fine Tune** or **LoRA** preset in
OneTrainer. Both presets use the FLUX.3 Image Klein Base checkpoint. Use the
usual **Model**, **Concepts**, and **Training** tabs to configure training.
Accept the checkpoint's terms and set up Hugging Face access before loading it.

In **Sampling**, add a sample and open its settings with **…**, or click
**manual sample**. **Image edit conditioning** is enabled for new FLUX.3
samples. Set **Input image** and optionally **Total Pixel Resize (MP)**.
Leave resize blank for Klein's default sizing, or enter `1` for about one
megapixel. Turn conditioning off to sample from text alone. Write a caption
describing the desired result for sampling. The native sampler uses the live
Fine Tune or LoRA weights and the checkpoint's Flow Match Euler scheduler.

For cloud training and its samples, configure the usual **Cloud** tab.
OneTrainer uploads local sample references and resolves their cloud paths
for both scheduled and manual samples. An HTTP(S) reference is fetched by
the cloud host. Prefix a path with `cloud:` to use an existing cloud file.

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

## Standalone distilled inference CLI

The optional command-line workflow uses the distilled checkpoint. To run it
in a separate environment, use a CUDA-enabled PyTorch wheel appropriate for
your GPU.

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

## Run from your own machine

Once the cloud checkout and inference environment are installed, use an SSH
destination from your local machine. Local reference paths are uploaded to a
temporary cloud directory. HTTP(S) references are fetched by the cloud host.
The command saves the result locally and removes the staged files.

```bash
python scripts/flux3_edit.py \
  --ssh my-cloud-gpu \
  --image "/path/on/this/machine/input.png" \
  --prompt "Turn the scene into a moonlit night." \
  --total-pixel-resize-mp 1 \
  --output edits/moonlit.png
```

The remote checkout defaults to `/workspace/OneTrainer`. Set `--remote-repo`
or `--remote-python` if your cloud setup uses different locations. Configure
the SSH port and key in your SSH config if needed.

**Total Pixel Resize (MP)** is optional. Omit the flag or pass
`--total-pixel-resize-mp ""` to leave reference sizes to the default Klein
workflow, including its built-in size limits. A number such as `1` resizes
each reference to about one million pixels, retaining its aspect ratio and
rounding to the model's 16-pixel grid. The first resized reference sets the
output dimensions.

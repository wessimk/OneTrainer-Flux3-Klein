"""Run the FLUX.3 Image Klein image-conditioned workflow."""

import argparse
import math
import shlex
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

MODEL = "black-forest-labs/flux-3-image-klein"
WORKFLOW = "image_conditioned"


def is_url(reference):
    return urlsplit(reference).scheme in ("http", "https")


def megapixels(value):
    if not value.strip():
        return None
    try:
        size = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("enter a positive number of megapixels") from None
    if not math.isfinite(size) or size <= 0 or not math.isfinite(size * 1_000_000):
        raise argparse.ArgumentTypeError("enter a positive finite number of megapixels")
    return size


def resize_image(image, size):
    from PIL import Image

    scale = math.sqrt(size * 1_000_000 / (image.width * image.height))
    # Klein encodes a 16-pixel grid.
    dimensions = tuple(max(16, round(edge * scale / 16) * 16) for edge in image.size)
    return image.resize(dimensions, Image.Resampling.LANCZOS)


def run_remote(args):
    def ssh(command, **kwargs):
        return subprocess.run(["ssh", "--", args.ssh, command], check=True, **kwargs)

    remote_dir = ssh("mktemp -d", stdout=subprocess.PIPE, text=True).stdout.strip()
    try:
        references = []
        for index, reference in enumerate(args.image):
            if is_url(reference):
                references.append(reference)
                continue
            remote_image = str(PurePosixPath(remote_dir) / f"reference-{index}")
            with Path(reference).expanduser().open("rb") as source:
                ssh(shlex.join(["tee", remote_image]) + " >/dev/null", stdin=source)
            references.append(remote_image)

        remote_output = str(PurePosixPath(remote_dir) / ("edit" + args.output.suffix))
        command = [
            args.remote_python, "scripts/flux3_edit.py", "--prompt", args.prompt,
            "--output", remote_output, "--seed", str(args.seed), "--steps", str(args.steps),
            "--model", args.model,
        ]
        if args.text_to_image:
            command.append("--text-to-image")
        for reference in references:
            command.extend(["--image", reference])
        if args.total_pixel_resize_mp is not None:
            command.extend(["--total-pixel-resize-mp", str(args.total_pixel_resize_mp)])
        if args.cpu_offload:
            command.append("--cpu-offload")
        ssh(f"cd {shlex.quote(args.remote_repo)} && {shlex.join(command)}")

        result = ssh(shlex.join(["cat", remote_output]), stdout=subprocess.PIPE).stdout
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(result)
    finally:
        subprocess.run(["ssh", "--", args.ssh, shlex.join(["rm", "-rf", "--", remote_dir])],
                       check=False)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", default=[],
                        help="Reference image path or HTTP(S) URL. Repeat in prompt order.")
    parser.add_argument("--model", default=MODEL, help="Diffusers checkpoint for FLUX.3 Klein.")
    parser.add_argument("--text-to-image", action="store_true", help="Generate without image conditioning.")
    parser.add_argument("--prompt", required=True, help="Edit instruction for the prompt upsampler.")
    parser.add_argument("--output", type=Path, default=Path("edit.png"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, choices=range(4, 17), default=16)
    parser.add_argument("--cpu-offload", action="store_true",
                        help="Move model components to CUDA as needed.")
    parser.add_argument("--total-pixel-resize-mp", type=megapixels, metavar="MP",
                        help="Total Pixel Resize (MP). Leave blank to use original dimensions.")
    parser.add_argument("--ssh", metavar="HOST",
                        help="Cloud SSH destination, such as an alias from ~/.ssh/config.")
    parser.add_argument("--remote-repo", default="/workspace/OneTrainer",
                        help="Absolute path to the cloud checkout.")
    parser.add_argument("--remote-python", default=".venv-flux3/bin/python",
                        help="Python executable on the cloud host, relative to the checkout or absolute.")
    args = parser.parse_args()

    if args.text_to_image and args.image:
        parser.error("--text-to-image cannot be used with references")
    if not args.text_to_image and not args.image:
        parser.error("image conditioning requires at least one --image")
    if args.total_pixel_resize_mp is not None and not args.image:
        parser.error("megapixel resizing requires a reference image")
    if len(args.image) > 10:
        parser.error("FLUX.3 supports up to 10 reference images")
    if not args.prompt.strip():
        parser.error("--prompt must contain an edit instruction")
    for path in args.image:
        if not is_url(path) and not Path(path).expanduser().is_file():
            parser.error(f"reference image does not exist: {path}")

    if args.ssh:
        run_remote(args)
        return

    import torch

    from diffusers import ComponentsManager, FlowMatchEulerDiscreteScheduler, ModularPipeline
    from diffusers.utils import load_image

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("the FLUX.3 editing workflow requires CUDA with bfloat16 support")

    images = [load_image(path if is_url(path) else str(Path(path).expanduser())) for path in args.image]
    dimensions = {}
    if args.total_pixel_resize_mp is not None:
        images = [resize_image(image, args.total_pixel_resize_mp) for image in images]
        dimensions = {"height": images[0].height, "width": images[0].width}
    if images:
        dimensions["image"] = images[0] if len(images) == 1 else images
    manager = ComponentsManager() if args.cpu_offload else None
    pipeline = ModularPipeline.from_pretrained(
        args.model, workflow="text2image" if args.text_to_image else WORKFLOW, components_manager=manager,
    )
    pipeline.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
    # Keep the pretrained scheduler configuration, including the model's shift.
    if not isinstance(pipeline.scheduler, FlowMatchEulerDiscreteScheduler):
        raise RuntimeError("Expected the checkpoint's FlowMatchEulerDiscreteScheduler")

    if manager is None:
        pipeline.to("cuda")
    else:
        manager.enable_auto_cpu_offload(device="cuda")

    with torch.inference_mode():
        result = pipeline(
            prompt=args.prompt,
            generator=torch.Generator().manual_seed(args.seed),
            num_inference_steps=args.steps,
            output="images",
            **dimensions,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result[0].save(args.output)


if __name__ == "__main__":
    main()

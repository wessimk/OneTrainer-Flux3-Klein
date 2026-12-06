"""Run the FLUX.3 Image Klein image-conditioned workflow."""

import argparse
from pathlib import Path

MODEL = "black-forest-labs/flux-3-image-klein"
WORKFLOW = "image_conditioned"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, action="append", required=True,
                        help="Reference image. Repeat in the order used by the prompt.")
    parser.add_argument("--prompt", required=True, help="Edit instruction for the prompt upsampler.")
    parser.add_argument("--output", type=Path, default=Path("edit.png"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, choices=range(4, 17), default=16)
    parser.add_argument("--cpu-offload", action="store_true",
                        help="Move model components to CUDA as needed.")
    args = parser.parse_args()

    if len(args.image) > 10:
        parser.error("FLUX.3 supports up to 10 reference images")
    if not args.prompt.strip():
        parser.error("--prompt must contain an edit instruction")
    for path in args.image:
        if not path.is_file():
            parser.error(f"reference image does not exist: {path}")

    import torch

    from diffusers import ComponentsManager, FlowMatchEulerDiscreteScheduler, ModularPipeline
    from diffusers.utils import load_image

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("the FLUX.3 editing workflow requires CUDA with bfloat16 support")

    images = [load_image(str(path)) for path in args.image]
    reference = images[0] if len(images) == 1 else images
    manager = ComponentsManager() if args.cpu_offload else None
    pipeline = ModularPipeline.from_pretrained(
        MODEL, workflow=WORKFLOW, components_manager=manager,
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
            image=reference,
            generator=torch.Generator().manual_seed(args.seed),
            num_inference_steps=args.steps,
            output="images",
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result[0].save(args.output)


if __name__ == "__main__":
    main()

import argparse
import os


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tesla-generate",
        description="Generate a 4D Gaussian Splatting animation from a reference image and a motion prompt.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--image", help="reference image (RGBA, or RGB with a plain background)")
    parser.add_argument("--prompt", help="a sentence describing the motion")
    parser.add_argument("--pairs", help="text file with one '<image>\\t<prompt>' per line; relative image paths are relative to this file")
    parser.add_argument("--output_dir", default="outputs", help="where the results are written")
    parser.add_argument("--weights", default=None,
                        help="local directory or Hugging Face repository of the TESLA weights "
                             "(default: weights/ in the current directory, else weights/ in the repository)")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--ss_steps", type=int, default=None, help="sampling steps of stage 1 (default: pipeline.json)")
    parser.add_argument("--ss_cfg", type=float, default=None, help="guidance strength of stage 1 (default: pipeline.json)")
    parser.add_argument("--slat_steps", type=int, default=None, help="sampling steps of stage 2 (default: pipeline.json)")
    parser.add_argument("--slat_cfg", type=float, default=None, help="guidance strength of stage 2 (default: pipeline.json)")
    parser.add_argument("--resolution", type=int, default=512, help="resolution of the rendered videos")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--orbit_cycles", type=int, default=4, help="motion cycles in the orbit video (one camera circle)")
    parser.add_argument("--front_yaw", type=float, default=3.141592653589793, help="camera yaw of the front-view video (radians)")
    parser.add_argument("--front_pitch", type=float, default=0.0, help="camera pitch of the front-view video (radians)")
    parser.add_argument("--save_ply", action="store_true", help="also save the 4D Gaussians as PLY (0.1-1.5 GB per sample)")
    return parser


def collect_samples(args) -> list:
    """
    The (image path, prompt) pairs to generate, from --pairs or from --image and --prompt.
    """
    if args.pairs:
        root = os.path.dirname(os.path.abspath(args.pairs))
        samples = []
        with open(args.pairs, encoding="utf-8-sig") as f:
            for lineno, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                image, sep, prompt = line.partition("\t")
                if not sep or not image.strip() or not prompt.strip():
                    raise ValueError(f"{args.pairs}, line {lineno}: expected '<image>\\t<prompt>', separated by a tab")
                samples.append((os.path.join(root, image.strip()), prompt.strip()))
        return samples
    return [(args.image, args.prompt)]


def default_weights() -> str:
    """
    `weights/` in the current directory if it exists, else `weights/` in the repository (for an editable install).
    """
    repo_weights = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")
    if not os.path.isdir("weights") and os.path.isdir(repo_weights):
        return repo_weights
    return "weights"


def sampler_params(steps, cfg) -> dict:
    params = {}
    if steps is not None:
        params['steps'] = steps
    if cfg is not None:
        params['cfg_strength'] = cfg
    return params


def main():
    parser = build_parser()
    args = parser.parse_args()
    if not args.pairs and not (args.image and args.prompt):
        parser.error("give --image and --prompt, or --pairs")
    try:
        samples = collect_samples(args)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    if not samples:
        parser.error(f"no '<image>\\t<prompt>' lines in {args.pairs}")
    missing = [image for image, _ in samples if not os.path.isfile(image)]
    if missing:
        parser.error(f"image not found: {missing[0]}" + (f" (and {len(missing) - 1} more)" if len(missing) > 1 else ""))

    import imageio
    from PIL import Image
    from .pipeline import TeslaPipeline
    from .rendering import render_orbit_video, render_fixed_view_video

    pipeline = TeslaPipeline.from_pretrained(args.weights or default_weights()).cuda()
    os.makedirs(args.output_dir, exist_ok=True)
    used_names = set()
    for image_path, prompt in samples:
        name = os.path.splitext(os.path.basename(image_path))[0]
        if name in used_names:
            name = f"{name}_{len(used_names)}"
        used_names.add(name)
        print(f"[{len(used_names)}/{len(samples)}] {name}: {prompt}")

        outputs = pipeline.run(
            Image.open(image_path),
            prompt,
            seed=args.seed,
            ss_sampler_params=sampler_params(args.ss_steps, args.ss_cfg),
            slat_sampler_params=sampler_params(args.slat_steps, args.slat_cfg),
        )
        gaussians = outputs['gaussians']
        prefix = os.path.join(args.output_dir, name)
        outputs['image'].save(f"{prefix}_input.png")
        orbit = render_orbit_video(gaussians, num_cycles=args.orbit_cycles, resolution=args.resolution)
        imageio.mimsave(f"{prefix}_orbit.mp4", orbit, fps=args.fps)
        front = render_fixed_view_video(gaussians, yaw=args.front_yaw, pitch=args.front_pitch, resolution=args.resolution)
        imageio.mimsave(f"{prefix}_front.mp4", front, fps=args.fps)
        if args.save_ply:
            gaussians.save_ply(f"{prefix}_4dgs.ply")
    print(f"Saved results to {os.path.abspath(args.output_dir)}")


if __name__ == "__main__":
    main()

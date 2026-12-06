"""Evaluate a HiGAN checkpoint and save individual IAM preview grids."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ckpt", type=Path, help="Local checkpoint path")
    source.add_argument("--hf-repo", help="Hugging Face model repo: owner/name")
    parser.add_argument("--hf-filename", default="last.pth")
    parser.add_argument("--hf-revision", help="Hugging Face branch, tag, or commit")
    config = parser.add_mutually_exclusive_group()
    config.add_argument("--config", type=Path, help="Training YAML on disk")
    config.add_argument("--hf-config", help="Training YAML path inside --hf-repo")
    parser.add_argument("--data-root", type=Path, help="Directory containing test_32.hdf5")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"),
                        help="Find the newest matching last.pth here when no source is specified")
    parser.add_argument("--output", type=Path, default=Path("eval_output"))
    parser.add_argument("--device", help="Override the device in the YAML, e.g. cuda:0")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--num-previews", type=int, default=12)
    args = parser.parse_args()
    if args.hf_config and not args.hf_repo:
        parser.error("--hf-config requires --hf-repo")
    if args.num_previews < 1:
        parser.error("--num-previews must be at least 1")
    return args


def preview_pairs(dataset, count, seed):
    """Pick distinct words from each selected writer."""
    by_writer = defaultdict(list)
    for index, writer in enumerate(dataset.wids):
        by_writer[int(writer)].append(index)

    rng = np.random.default_rng(seed)
    pairs = []
    for writer in rng.permutation(sorted(by_writer)):
        indices = rng.permutation(by_writer[int(writer)]).tolist()
        ref_index = indices[0]
        ref_img, ref_label, _ = dataset[ref_index]
        for target_index in indices[1:]:
            target_img, target_label, _ = dataset[target_index]
            if torch.equal(ref_label, target_label):
                continue
            pairs.append((ref_index, target_index, ref_img, ref_label, target_img, target_label))
            break
        if len(pairs) == count:
            break
    return pairs


@torch.inference_mode()
def save_previews(model, cfg, dataset, output, count, seed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    noise_rng = torch.Generator(device="cpu").manual_seed(seed)
    device = model.device
    noise_dim = cfg.GenModel.style_dim - cfg.EncModel.style_dim
    records = []
    for ref_index, target_index, ref_img, ref_label, target_img, target_label in preview_pairs(
        dataset, count, seed
    ):
        ref_batch, ref_widths, *_ = model.collect_fn([
            (ref_img, ref_label, int(dataset.wids[ref_index]))
        ])
        style = model.models.E(
            ref_batch.to(device), ref_widths.to(device), model.models.W.cnn_backbone,
            vae_mode=False,
        )
        noise = torch.randn(1, noise_dim, generator=noise_rng).to(device=device, dtype=style.dtype)
        target_length = target_label.numel()
        generated = model.models.G(
            torch.cat((noise, style), dim=1),
            target_label.unsqueeze(0).to(device, dtype=torch.long),
            torch.tensor([target_length], device=device),
        )[0, :, :, :target_length * cfg.char_width].cpu()

        ref_text = "".join(model.alphabet[i] for i in ref_label.tolist())
        target_text = "".join(model.alphabet[i] for i in target_label.tolist())
        panels = [
            (f"Reference [{ref_index}] — {ref_text}", ref_img),
            (f"Ground truth [{target_index}] — {target_text}", target_img),
            (f"Generated — {target_text}", generated),
        ]
        width = max(image.shape[-1] for _, image in panels)
        writer = int(dataset.wids[ref_index])
        path = output / f"writer_{writer}_ref_{ref_index}_target_{target_index}.png"
        fig, axes = plt.subplots(3, 1, figsize=(11, 5), layout="constrained")
        for ax, (title, image) in zip(axes, panels):
            ax.imshow(image.squeeze(0).numpy(), cmap="gray_r", vmin=-1, vmax=1,
                      interpolation="nearest")
            ax.set_xlim(-0.5, width - 0.5)
            ax.set_title(title, loc="left")
            ax.axis("off")
        fig.suptitle(f"Writer {writer}")
        fig.savefig(path, dpi=160)
        plt.close(fig)
        records.append({
            "image": str(path),
            "writer": writer,
            "reference_index": ref_index,
            "target_index": target_index,
            "reference_text": ref_text,
            "target_text": target_text,
        })
    return records


def main():
    args = parse_args()
    from lib.datasets import get_dataset
    from lib.utils import yaml2config
    from networks import get_model

    config_path = args.config or Path("configs/configs.yml")
    checkpoint = args.ckpt
    if args.hf_repo:
        from huggingface_hub import hf_hub_download

        download_args = {"repo_id": args.hf_repo, "repo_type": "dataset",
                         "revision": args.hf_revision}
        checkpoint = Path(hf_hub_download(filename=args.hf_filename, **download_args))
        if args.hf_config:
            config_path = Path(hf_hub_download(filename=args.hf_config, **download_args))

    cfg = yaml2config(str(config_path))
    if checkpoint is None:
        pattern = f"{config_path.stem}-*/{cfg.training.ckpt_dir}/last.pth"
        candidates = [path for path in args.runs_dir.glob(pattern) if path.is_file()]
        if not candidates:
            raise FileNotFoundError(f"No checkpoints match {args.runs_dir / pattern}. Use --ckpt to select a file.")
        checkpoint = max(candidates, key=lambda path: (path.stat().st_mtime_ns, path.name, str(path)))
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if args.data_root:
        os.environ["SPISGAN_ROOT"] = str(args.data_root.resolve())
    if cfg.dataset != "spisgan_iam":
        raise ValueError("Preview requires the spisgan_iam HDF5 dataset.")
    if args.device:
        cfg.device = args.device
    cfg.seed = args.seed
    cfg.valid.dset_split = "test"

    print(f"Checkpoint: {checkpoint}\nConfig: {config_path}", flush=True)
    model = get_model(cfg.model)(cfg)
    model.load(str(checkpoint), map_location="cpu")
    model.set_mode("eval")

    preview_dir = args.output / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    dataset = get_dataset(cfg.dataset, "test")
    try:
        records = save_previews(model, cfg, dataset, preview_dir, args.num_previews, args.seed)
    finally:
        dataset.close()
    if not records:
        raise ValueError("No same-writer preview pairs with different text found.")
    (args.output / "previews.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(records)} previews to {preview_dir}", flush=True)

    # Keep FID/KID sampling independent of preview calls and model initialization.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    scores = model.validate(guided=True)
    result = {
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "split": "test",
        "seed": args.seed,
        "fid": float(scores["FID"]),
        "kid_x100": float(scores["KID"]),
        "kid_raw": float(scores["KID"]) / 100,
    }
    metrics_path = args.output / "metrics.json"
    metrics_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

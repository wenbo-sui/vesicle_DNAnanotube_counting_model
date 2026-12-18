"""CLI entry point for generating offline simulated Vesicle + DNA Nanotube Z-stack training datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import shutil
from typing import Any

from tqdm import tqdm

from vesicle_dna.simulation.generator import VesicleNanotubeSimulator
from vesicle_dna.utils.io import (
    export_sample_tiffs,
    load_yaml_config,
    save_training_sample_npz,
    write_manifest_csv,
)
from vesicle_dna.utils.visualization import save_sample_preview


def _generate_one_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker function for parallel sample generation."""
    simulator = VesicleNanotubeSimulator(task["config"])
    sample = simulator.generate_sample(seed=task["seed"], sample_id=task["sample_id"])
    save_training_sample_npz(
        sample=sample,
        out_dir=task["split_dir"],
        save_optical_zstack=task["save_optical_zstack"],
        save_tangent_field=task["save_tangent_field"],
        save_instance_mask=task["save_instance_mask"],
    )
    if task["export_tiff"]:
        export_sample_tiffs(sample, task["tiff_dir"])
    if task["save_preview"]:
        save_sample_preview(sample, Path(task["preview_dir"]) / f"{sample.sample_id}_preview.png")

    meta = dict(sample.metadata)
    meta["split"] = task["split"]
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Vesicle + DNA Nanotube 2D/3D Z-stack dataset for model training."
    )
    parser.add_argument("--config", type=str, default="configs/simulation.yaml", help="Path to simulation YAML config.")
    parser.add_argument("--out-dir", type=str, default="data/simulated", help="Output dataset root directory.")
    parser.add_argument("--num-train", type=int, default=100, help="Number of training samples to generate.")
    parser.add_argument("--num-val", type=int, default=20, help="Number of validation samples to generate.")
    parser.add_argument("--num-test", type=int, default=20, help="Number of test samples to generate.")
    parser.add_argument("--seed", type=int, default=2026, help="Master random seed for reproducibility.")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel CPU worker processes.")
    parser.add_argument(
        "--save-previews",
        type=int,
        default=6,
        help="Number of multi-panel diagnostic PNG previews to save per split.",
    )
    parser.add_argument(
        "--export-tiffs",
        type=int,
        default=3,
        help="Number of ImageJ/Fiji 16-bit 3D Z-stack TIFF sets to export for visual inspection.",
    )
    parser.add_argument(
        "--no-optical-zstack",
        action="store_true",
        help="Omit storing full noisy 3D optical_zstack in .npz to reduce disk footprint.",
    )
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Copy config snapshot for dataset provenance
    shutil.copy2(args.config, out_root / "simulation_config_snapshot.yaml")

    splits = [
        ("train", args.num_train, 0),
        ("val", args.num_val, 1_000_000),
        ("test", args.num_test, 2_000_000),
    ]

    tasks: list[dict[str, Any]] = []
    for split_name, count, seed_offset in splits:
        if count <= 0:
            continue
        split_dir = out_root / split_name
        preview_dir = out_root / "previews" / split_name
        tiff_dir = out_root / "tiffs" / split_name
        for idx in range(count):
            tasks.append(
                {
                    "config": config,
                    "split": split_name,
                    "sample_id": f"{split_name}_{idx:05d}",
                    "seed": args.seed + seed_offset + idx,
                    "split_dir": str(split_dir),
                    "preview_dir": str(preview_dir),
                    "tiff_dir": str(tiff_dir),
                    "save_preview": idx < args.save_previews,
                    "export_tiff": (split_name == "train" and idx < args.export_tiffs),
                    "save_optical_zstack": not args.no_optical_zstack,
                    "save_tangent_field": True,
                    "save_instance_mask": True,
                }
            )

    all_metadata: list[dict[str, Any]] = []
    if args.workers <= 1:
        for t in tqdm(tasks, desc="Simulating vesicles"):
            all_metadata.append(_generate_one_worker(t))
    else:
        try:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_generate_one_worker, t) for t in tasks]
                for fut in tqdm(as_completed(futures), total=len(futures), desc="Simulating vesicles"):
                    all_metadata.append(fut.result())
        except PermissionError:
            for t in tqdm(tasks, desc="Simulating vesicles (single-process fallback)"):
                all_metadata.append(_generate_one_worker(t))

    all_metadata.sort(key=lambda m: (m["split"], m["sample_id"]))
    manifest_path = out_root / "manifest.csv"
    write_manifest_csv(all_metadata, manifest_path)

    counts = [m["true_count"] for m in all_metadata]
    lengths = [L for m in all_metadata for L in m["true_lengths_um"]]
    summary = {
        "total_samples": len(all_metadata),
        "splits": {s: n for s, n, _ in splits if n > 0},
        "grid_size": config["volume"]["grid_size"],
        "voxel_size_um": config["volume"]["voxel_size_um"],
        "mean_nanotube_count": round(sum(counts) / max(len(counts), 1), 2),
        "min_nanotube_count": min(counts) if counts else 0,
        "max_nanotube_count": max(counts) if counts else 0,
        "mean_single_tube_length_um": round(sum(lengths) / max(len(lengths), 1), 2),
        "manifest_csv": str(manifest_path),
    }
    with open(out_root / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nDataset generation complete!")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

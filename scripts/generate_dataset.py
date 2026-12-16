"""CLI entry point for generating offline simulated 2D-image + 3D-Zstack datasets."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulated vesicle DNA nanotube Z-stack dataset.")
    parser.add_argument("--config", type=str, default="configs/simulation.yaml", help="Path to simulation YAML config.")
    parser.add_argument("--num-samples", type=int, default=100, help="Number of simulated vesicles to generate.")
    parser.add_argument("--out-dir", type=str, default="data/simulated", help="Output directory.")
    args = parser.parse_args()
    print(f"[Stub] Ready to generate {args.num_samples} samples using {args.config} -> {args.out_dir}")


if __name__ == "__main__":
    main()

"""CLI entry point for single-image inference: 2D micrograph -> 3D Z-stack (.tif) + count & 3D lengths (.csv)."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct 3D Z-stack and measure DNA nanotubes from 2D image.")
    parser.add_argument("--input", type=str, required=True, help="Input 2D image or directory of images.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint.")
    parser.add_argument("--out-dir", type=str, default="data/predictions", help="Directory for output Z-stacks and CSV.")
    args = parser.parse_args()
    print(f"[Stub] Inference on {args.input} -> {args.out_dir}")


if __name__ == "__main__":
    main()

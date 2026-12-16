"""CLI entry point for evaluating 3D Z-stack PSNR/Dice, nanotube count MAE, and length relative error."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained model on validation/test dataset.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained checkpoint.")
    args = parser.parse_args()
    print(f"[Stub] Ready to evaluate checkpoint: {args.checkpoint}")


if __name__ == "__main__":
    main()

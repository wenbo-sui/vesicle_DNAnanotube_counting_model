"""CLI entry point for training the 2D-to-3D Z-stack reconstruction model."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2D-to-3D vesicle DNA nanotube reconstruction model.")
    parser.add_argument("--sim-config", type=str, default="configs/simulation.yaml", help="Simulation config path.")
    parser.add_argument("--train-config", type=str, default="configs/train.yaml", help="Training config path.")
    args = parser.parse_args()
    print(f"[Stub] Ready to train with {args.train_config} and {args.sim_config}")


if __name__ == "__main__":
    main()

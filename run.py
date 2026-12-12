"""Application entry point."""

import argparse

from production_app.logging_config import setup_logging
from production_app.main import run_prediction, run_training


def main() -> None:
    """Run training or prediction workflow."""

    parser = argparse.ArgumentParser(description="ML Production Application")

    parser.add_argument(
        "mode",
        choices=["train", "predict"],
        help="Choose training or prediction mode.",
    )

    args = parser.parse_args()

    setup_logging()

    if args.mode == "train":
        run_training()
    else:
        run_prediction()


if __name__ == "__main__":
    main()

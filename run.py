"""Application entry point."""

import argparse
import logging

from production_app.logging_config import setup_logging
from production_app.main import run_prediction, run_training

logger = logging.getLogger(__name__)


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

    try:
        if args.mode == "train":
            run_training()
        else:
            run_prediction()

    except FileNotFoundError:
        logger.error(
            "Saved model not found. Please train the model first using: "
            "uv run python run.py train"
        )
        raise SystemExit(1)

    except (RuntimeError, ValueError) as exc:
        logger.error("Workflow failed: %s", exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

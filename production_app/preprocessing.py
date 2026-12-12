"""Data preprocessing."""

import logging

from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


def create_preprocessor() -> StandardScaler:
    """Create a feature scaling transformer."""

    logger.info("Creating StandardScaler preprocessor")

    return StandardScaler()

"""vLLM general-plugin entry point (``vllm.general_plugins``).

Stage 1 ships only the framework-agnostic memory engine; the vLLM / vLLM-Omni
runtime integration is registered here in Stage 2. Until then registration is
a deliberate no-op so that installing this package never alters vLLM.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def register() -> None:
    """Called by vLLM when it loads general plugins."""
    logger.debug("lore_omni plugin loaded: runtime integration is not enabled in this release")

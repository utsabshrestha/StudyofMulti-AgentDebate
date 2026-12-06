"""Method registry. TODO(worker): register each implemented method here."""
from __future__ import annotations

from madlab.methods.base import Method

REGISTRY: dict[str, type[Method]] = {}
# e.g. REGISTRY["debate"] = Debate

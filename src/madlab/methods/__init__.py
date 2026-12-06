"""Method registry: config `type` -> Method class."""
from __future__ import annotations

from madlab.methods.base import Method
from madlab.methods.debate import Debate
from madlab.methods.self_consistency import SelfConsistency
from madlab.methods.self_reflection import SelfReflection
from madlab.methods.single import Single

REGISTRY: dict[str, type[Method]] = {
    "single": Single,
    "self_consistency": SelfConsistency,
    "self_reflection": SelfReflection,
    "debate": Debate,
}

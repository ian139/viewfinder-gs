"""Live capture coaching adapter and local web HUD for Viewfinder-GS."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from viewfinder_gs.bridge.live_adapter import (
    CameraPose,
    CoachingInstruction,
    LiveAdapter,
    compute_coaching_deltas,
    format_coaching_text,
    generate_candidate_ring,
)

if TYPE_CHECKING:
    from viewfinder_gs.bridge.server import (
        LiveCoachHTTPServer,
        LiveCoachSession,
        create_server,
    )

_SERVER_EXPORTS = frozenset({"LiveCoachHTTPServer", "LiveCoachSession", "create_server"})


def __getattr__(name: str) -> Any:
    """Lazy-load server symbols so `python -m viewfinder_gs.bridge.server` emits zero runpy warnings."""
    if name in _SERVER_EXPORTS:
        from viewfinder_gs.bridge import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_SERVER_EXPORTS])


__all__ = [
    "CameraPose",
    "CoachingInstruction",
    "LiveAdapter",
    "LiveCoachHTTPServer",
    "LiveCoachSession",
    "compute_coaching_deltas",
    "create_server",
    "format_coaching_text",
    "generate_candidate_ring",
]

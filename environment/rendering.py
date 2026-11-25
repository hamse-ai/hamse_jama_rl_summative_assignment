"""Small text renderer for inspecting a simulation episode in a terminal."""

from __future__ import annotations

from environment.custom_env import MaternRouteEnv


def render_state(env: MaternRouteEnv) -> str:
    """Return the environment's concise ANSI state description."""
    return str(env.render() or "")

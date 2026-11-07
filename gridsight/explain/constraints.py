"""Turn controller `binding_constraint` values into short human-readable text."""
from __future__ import annotations

import pandas as pd

TEXT = {
    "none": "Chargers ran at their own limit; nothing constrained the schedule.",
    "transformer": "Power was cut because the transformer headroom (after P90 reserve) was reached.",
    "price": "Charging was deferred to cheaper time steps; the hub cap was not reached.",
    "stub": "Placeholder schedule from the stub pipeline; no optimiser constrained it.",
    "departure": "Some vehicles leave before their requested energy can be delivered.",
}
# Most severe first, used to break ties when choosing the dominant constraint.
_SEVERITY = ["transformer", "departure", "price", "none"]


def explain_constraint(name: str) -> str:
    return TEXT.get(name, f"Constraint '{name}' (no description available).")


def explain_binding_constraints(schedule: pd.DataFrame) -> dict:
    """Summarise a `schedule` frame: counts per constraint, the dominant non-`none` one, and text."""
    if schedule.empty:
        return {"dominant": "none", "counts": {}, "text": "No schedule rows; nothing was constrained."}
    counts = schedule.binding_constraint.value_counts().to_dict()
    bound = {k: v for k, v in counts.items() if k != "none"}
    rank = {k: i for i, k in enumerate(_SEVERITY)}
    dominant = min(bound, key=lambda k: (-bound[k], rank.get(k, 99), k)) if bound else "none"
    parts = [explain_constraint(dominant)]
    if bound:
        parts.append(f"{bound[dominant]} of {len(schedule)} charger-steps were limited by {dominant}.")
    others = sorted(k for k in bound if k != dominant)
    if others:
        parts.append("Also seen: " + ", ".join(others) + ".")
    return {"dominant": dominant, "counts": {k: int(v) for k, v in sorted(counts.items())},
            "text": " ".join(parts)}

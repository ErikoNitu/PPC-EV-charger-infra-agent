"""Assemble the explanation payload stored in `decision_record.explanation` (see package docstring)."""
from __future__ import annotations

SCHEMA = "explanation/v1"


def _attr_text(a: dict) -> str:
    top = a["top_features"][:3]
    return f"Top drivers ({a['target']}): " + ", ".join(f"{t['feature']} ({t['contribution']:+.2f})" for t in top) + "."


def build_explanation(reason: str, *, attributions: dict | None = None, similar: dict | None = None,
                      binding: dict | None = None, extra: dict | None = None) -> dict:
    out: dict = {"schema": SCHEMA, "reason": reason}
    texts = [reason]
    if attributions:
        out["feature_attributions"] = attributions
        texts.append(_attr_text(attributions))
    if similar:
        out["similar_stations"] = similar
        texts.append(similar["text"])
    if binding:
        out["binding_constraint"] = binding
        texts.append(binding["text"])
    out["summary"] = " ".join(texts)
    out.update(extra or {})
    return out

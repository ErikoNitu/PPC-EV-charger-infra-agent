"""Explanations for decision records (GRI-31): feature attributions, similar sites, binding constraints.

`build_explanation` assembles the structured payload stored in the `decision_record.explanation`
JSON string. Format (version `explanation/v1`), all keys optional except `schema`, `summary`, `reason`:

    {"schema": "explanation/v1",
     "reason": str,                        # one-line why (kept for older readers)
     "summary": str,                       # short human-readable text combining all parts
     "feature_attributions": {             # from an Explainer (Model A: LightGBM pred_contrib)
         "method": str, "model": str, "target": "p50", "base_value": float,
         "top_features": [{"feature", "contribution", "value"}, ...]},   # sorted by |contribution| desc
     "similar_stations": {"query": h3_id, "neighbours": [...], "text": str},
     "binding_constraint": {"dominant": str, "counts": {...}, "text": str}}
"""
from gridsight.explain.constraints import explain_binding_constraints, explain_constraint
from gridsight.explain.payload import build_explanation
from gridsight.explain.shap_explainer import Explainer, LGBMExplainer, ModelBExplainer, get_explainer
from gridsight.explain.similar import similar_stations

__all__ = ["Explainer", "LGBMExplainer", "ModelBExplainer", "build_explanation", "explain_binding_constraints",
           "explain_constraint", "get_explainer", "similar_stations"]

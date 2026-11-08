"""Dashboard pages using pipeline outputs and optional trained world-model previews."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from app import data


@dataclass
class Ctx:
    out: Path                                   # pipeline output directory
    sa: pd.DataFrame | None                     # site_assessment (None when missing or invalid)
    sa_error: str | None = None
    dropped_ids: list[str] = field(default_factory=list)   # rows whose h3_id is not a valid H3 cell
    cells: pd.DataFrame | None = None           # all H3 cells with heuristic demand (real runs)
    stations: pd.DataFrame | None = None
    zones: pd.DataFrame | None = None           # grid zones: transformer_source osm (real position) or assumed
    headroom: pd.DataFrame | None = None        # base-load peak per transformer
    run_meta: dict = field(default_factory=dict)
    tid: dict = field(default_factory=dict)     # transformer id -> T-01 style label
    names: dict = field(default_factory=dict)   # h3_id -> OSM neighbourhood / sector name (real runs only)
    load_errors: list[str] = field(default_factory=list)

    @property
    def real(self) -> bool:
        return self.run_meta.get("mode") == "real"


SYNTHETIC_BANNER = ("Synthetic results: this run used demo inputs, not real data. "
                    "To replace them, run `make data FETCH=1 && make train && make eval`.")


def synthetic_banner(ctx: Ctx) -> str | None:
    """Banner text shown on every page unless the loaded run is a real-data run (run_meta mode 'real')."""
    return None if ctx.real else SYNTHETIC_BANNER


def grid_source_label(ctx: Ctx) -> str:
    """Describe the transformer positions actually present in this run."""
    zones = ctx.zones
    if zones is None or not {"transformer_id", "transformer_source"} <= set(zones.columns):
        return "grid: assumed positions and ratings"
    sources = zones.drop_duplicates("transformer_id").transformer_source
    mapped = int(sources.eq("osm").sum())
    if not mapped:
        return "grid: assumed positions and ratings"
    return f"grid: {mapped}/{len(sources)} OSM positions · assumed ratings"


def price_source_label(ctx: Ctx) -> str:
    """The current real-data loader records every flat-price fallback in its notes."""
    notes = ctx.run_meta.get("notes", []) or []
    if isinstance(notes, str):
        notes = [notes]
    if any(isinstance(note, str) and note.startswith("prices:") and "flat" in note.lower() for note in notes):
        return "Flat price fallback (assumed)"
    return "Day-ahead price · OPCOM PZU" if ctx.real else "Synthetic price scenario"


def load_ctx() -> Ctx:
    out = data.output_dir()
    errors = []

    def optional(name: str, ts_cols: tuple[str, ...] = ("ts",)):
        try:
            return data.read_table(name, out, ts_cols=ts_cols)
        except Exception as exc:  # noqa: BLE001 - allow navigation and regeneration with damaged optional output
            errors.append(f"Could not load {out / name}: {exc}")
            return None

    try:
        meta = data.read_json("run_meta.json", out, {}) or {}
        if not isinstance(meta, dict):
            raise ValueError("expected a JSON object")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"Could not load {out / 'run_meta.json'}: {exc}")
        meta = {}
    sa, err = None, None
    path = data.site_assessment_path()
    try:
        sa = data.load_site_assessment(path)
    except FileNotFoundError as exc:
        err = str(exc)
    except Exception as exc:  # noqa: BLE001 - contract problems become a message, not a stack trace
        err = f"Could not load {path}: {exc}"
    dropped: list[str] = []
    if sa is not None:
        import h3

        ok = sa.h3_id.map(lambda c: bool(h3.is_valid_cell(c)) if isinstance(c, str) else False)
        dropped = sorted(set(sa.h3_id[~ok]))
        sa = sa[ok].reset_index(drop=True)
    zones = optional("grid_zones.csv", ts_cols=())
    head = optional("transformer_headroom.csv", ts_cols=("peak_ts",))
    ids = list(zones.transformer_id) if zones is not None and "transformer_id" in zones else []
    nm = optional("cell_names.csv", ts_cols=())
    names = dict(zip(nm.h3_id, nm.name)) if nm is not None and {"h3_id", "name"} <= set(nm.columns) else {}
    return Ctx(out=out, sa=sa, sa_error=err, dropped_ids=dropped, cells=optional("cells.parquet", ts_cols=()),
               stations=optional("stations.parquet", ts_cols=()), zones=zones, headroom=head,
               run_meta=meta, tid=data.tid_labels(ids), names=names, load_errors=errors)


def cell_label(h3_id: str) -> str:
    """The H3-based label, used as the secondary label and as the fallback when no name exists."""
    return f"Cell {h3_id[4:10]}"


def cell_name(h3_id: str, names: dict | None = None) -> str:
    """OSM neighbourhood / sector name when known (GRI-66), else the H3 label."""
    n = (names or {}).get(h3_id)
    return n if isinstance(n, str) and n else cell_label(h3_id)


def cell_sub(h3_id: str, names: dict | None = None) -> str:
    """Secondary label (the H3 label) shown under a name; empty when the name is the H3 label itself."""
    return cell_label(h3_id) if cell_name(h3_id, names) != cell_label(h3_id) else ""


def ranked_sites(sa: pd.DataFrame, ctype: str | None = None, feasible_only: bool = False) -> pd.DataFrame:
    """Best charger type per cell (feasible preferred), ordered by score, with a 1-based rank."""
    df = sa if not ctype else sa[sa.charger_type == ctype]
    if feasible_only:
        df = df[df.feasible]
    best = (df.sort_values(["feasible", "score"], ascending=[False, False]).drop_duplicates("h3_id")
            .sort_values("score", ascending=False).reset_index(drop=True))
    best["rank"] = range(1, len(best) + 1)
    best["breakdown"] = best.score_breakdown.map(json.loads)
    return best


def site_status(row, low_confidence: float = 0.5) -> tuple[str, str]:
    if not row.feasible:
        return "Needs grid reinforcement", "bad"
    if row.confidence < low_confidence:
        return "Human review", "warn"
    return "Feasible", "ok"


def headroom_after(row, ctx: Ctx) -> tuple[str | None, float | None]:
    """(transformer label, % headroom left after the charger at the forecast peak)."""
    if ctx.zones is None:
        return None, None
    z = ctx.zones[ctx.zones.h3_id == row.h3_id]
    if z.empty:
        return None, None
    tid, rated = z.transformer_id.iloc[0], float(z.rated_kva.iloc[0])
    kw = float(row.breakdown.get("min_headroom_kw", 0.0))
    return ctx.tid.get(tid, tid), 100.0 * kw / (rated * 0.95)

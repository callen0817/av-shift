# -*- coding: utf-8 -*-
"""
reisource_scan2bim — Learned Architectural Priors
Combines canonical commercial BIM assemblies (calibrated from Eyes on Park.rvt)
with empirical multi-project distributions ingested from ReiSource's ground-truth
IFC corpus (`data/learned_priors_corpus.json`, built via `scripts/ingest_ifc_priors.py`).
"""

import json
import os

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CORPUS_PATH = os.path.join(_REPO_ROOT, "data", "learned_priors_corpus.json")

LEARNED_ARCHITECTURAL_PRIORS = {
    "project_grid_rules": {
        "snapping_mode": "Orthogonal_Grid_Dominant",
        "rationale": "Architectural conventions standardize demising boundaries to orthogonal axes (90-degree corners) rather than following minor physical framing taper or scan drift."
    },

    "datums": {
        "finish_floor_elevation": 0.000,
        "ceiling_grid_elevation": 2.743,   # 9'-0"
        "partition_top_elevation": 2.851,  # 9'-4 1/4" (extends above ACT ceiling for acoustic privacy)
        "structural_deck_elevation": 3.943 # 12'-11 1/4" (full underside of deck)
    },

    "wall_standards": {
        "demising_wall": {
            "thickness": 0.152,  # 6" Metal Stud / CMU Demising
            "height": 3.943,     # Extends to underside of structural deck
            "type": "Exterior_Demising"
        },
        "interior_partition": {
            "thickness": 0.127,  # 5" GWB on 3-5/8" Metal Stud
            "height": 2.851,     # Extends to above ceiling grid
            "type": "Interior_Partition"
        },
        "curtain_wall_pier": {
            "thickness": 0.305,  # 12" Structural Pier / Pilaster
            "height": 3.943,
            "type": "Storefront_Pier"
        },
        "low_divider": {
            "thickness": 0.102,  # 4" Pony Wall / Divider
            "height": 0.914,     # 36" Counter Height
            "type": "Low_Divider"
        }
    },

    "door_standards": {
        "commercial_storefront_double": {
            "width": 1.829,  # 6'-0"
            "height": 2.692, # 8'-10"
            "panel_type": "Glazed_Double_Aluminum"
        },
        "interior_single_standard": {
            "width": 0.914,  # 36" Clear ADA
            "height": 2.134, # 7'-0"
            "panel_type": "Flush_Wood_With_Glazing"
        },
        "interior_storage_single": {
            "width": 0.762,  # 30"
            "height": 2.134, # 7'-0"
            "panel_type": "Flush_Wood"
        }
    },

    "plumbing_ada_standards": {
        "water_closet": {
            "centerline_to_side_wall": 0.457, # 18" ADA requirement
            "mounting_height": 0.432,         # 17"-19" ADA seat height
            "carrier_type": "Wall-Hung Commercial"
        },
        "grab_bars": {
            "rear_wall_length": 0.914,        # 36" Grab Bar
            "side_wall_length": 1.067,        # 42" Grab Bar
            "mounting_height": 0.864          # 33"-36" AFF
        },
        "vanity_lavatory": {
            "rim_height": 0.864,              # 34" max AFF
            "knee_clearance_depth": 0.483     # 19" min
        }
    }
}

_CORPUS_CACHE = None


def load_learned_corpus(corpus_path=DEFAULT_CORPUS_PATH, force_reload=False):
    """Loads empirical multi-project IFC distributions if available."""
    global _CORPUS_CACHE
    if _CORPUS_CACHE is not None and not force_reload and corpus_path == DEFAULT_CORPUS_PATH:
        return _CORPUS_CACHE
    if not os.path.isfile(corpus_path):
        return None
    try:
        with open(corpus_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if corpus_path == DEFAULT_CORPUS_PATH:
            _CORPUS_CACHE = data
        return data
    except Exception:
        return None


def get_wall_thickness_catalog(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns canonical + empirically learned wall thickness modes (in meters)."""
    base = [0.102, 0.127, 0.152, 0.200, 0.250, 0.305, 0.356, 0.610]
    corpus = load_learned_corpus(corpus_path)
    if corpus:
        modes = corpus.get("distributions", {}).get("wall_thickness_all_m", {}).get("modes") or []
        merged = list(base)
        for m in modes:
            if 0.08 <= m <= 0.65 and all(abs(m - b) >= 0.020 for b in merged):
                merged.append(round(float(m), 3))
        return sorted(merged)
    return base


def get_door_width_catalog(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns canonical + empirically learned door width modes (in meters)."""
    base = [0.762, 0.813, 0.914, 0.965, 1.067, 1.829]
    corpus = load_learned_corpus(corpus_path)
    if corpus:
        modes = corpus.get("distributions", {}).get("door_width_m", {}).get("modes") or []
        merged = list(base)
        for m in modes:
            if 0.60 <= m <= 2.20 and all(abs(m - b) >= 0.045 for b in merged):
                merged.append(round(float(m), 3))
        return sorted(merged)
    return base


def get_door_priors(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns empirical door width/height bounds & medians (in meters) from ingested corpus."""
    defaults = {
        "width_min": 0.54,
        "width_median": 0.914,
        "width_max": 2.40,
        "height_min": 1.85,
        "height_median": 2.134,
        "height_max": 2.60,
    }
    corpus = load_learned_corpus(corpus_path)
    if not corpus:
        return defaults
    dist = corpus.get("distributions", {})
    dw = dist.get("door_width_m", {})
    dh = dist.get("door_height_m", {})
    if dw.get("count", 0) >= 5:
        defaults["width_min"] = max(0.50, round(float(dw["p10"]) - 0.08, 3))
        defaults["width_median"] = round(float(dw["median"]), 3)
        defaults["width_max"] = max(2.20, round(float(dw["p90"]) + 0.60, 3))
    if dh.get("count", 0) >= 5:
        defaults["height_min"] = max(1.80, round(float(dh["p10"]) - 0.10, 3))
        defaults["height_median"] = round(float(dh["median"]), 3)
        defaults["height_max"] = min(2.85, max(2.40, round(float(dh["p90"]) + 0.25, 3)))
    return defaults


def get_window_priors(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns empirical window sill/height/width priors (in meters)."""
    defaults = {
        "sill_min": 0.22,
        "sill_median": 0.72,
        "sill_max": 1.25,
        "height_min": 0.65,
        "height_median": 2.15,
        "width_min": 0.42,
        "width_max": 3.60,
    }
    corpus = load_learned_corpus(corpus_path)
    if not corpus:
        return defaults
    dist = corpus.get("distributions", {})
    ws = dist.get("window_sill_m", {})
    wh = dist.get("window_height_m", {})
    ww = dist.get("window_width_m", {})
    if ws.get("count", 0) >= 5:
        defaults["sill_min"] = max(0.18, round(float(ws["p10"]) - 0.05, 3))
        defaults["sill_median"] = round(float(ws["median"]), 3)
        defaults["sill_max"] = min(1.45, round(float(ws["p90"]) + 0.20, 3))
    if wh.get("count", 0) >= 5:
        defaults["height_median"] = round(float(wh["median"]), 3)
    if ww.get("count", 0) >= 5:
        defaults["width_max"] = max(3.20, round(float(ww["p90"]) + 0.80, 3))
    return defaults


def get_column_priors(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns empirical structural column cross-section bounds & modes (in meters) from ingested corpus."""
    defaults = {
        "dim_min": 0.095,
        "dim_median": 0.25,
        "dim_max": 1.35,
        "modes": [0.102, 0.200, 0.260, 0.355, 0.600, 0.700],
    }
    corpus = load_learned_corpus(corpus_path)
    if not corpus:
        return defaults
    cd = corpus.get("distributions", {}).get("column_dim_m", {})
    if cd.get("count", 0) >= 10:
        defaults["dim_min"] = max(0.09, round(float(cd["p10"]) - 0.01, 3))
        defaults["dim_median"] = round(float(cd["median"]), 3)
        defaults["dim_max"] = min(1.50, max(1.20, round(float(cd["p90"]) * 1.5, 3)))
        if cd.get("modes"):
            defaults["modes"] = cd["modes"]
    return defaults


def get_beam_priors(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns empirical structural beam cross-section bounds (in meters)."""
    defaults = {"width_min": 0.07, "width_max": 0.52, "depth_min": 0.10, "depth_max": 0.68}
    corpus = load_learned_corpus(corpus_path)
    if not corpus:
        return defaults
    dist = corpus.get("distributions", {})
    bw = dist.get("beam_width_m", {})
    bd = dist.get("beam_depth_m", {})
    if bw.get("count", 0) >= 10:
        defaults["width_min"] = max(0.06, round(float(bw["p10"]) - 0.02, 3))
        defaults["width_max"] = min(0.55, max(0.38, round(float(bw["p90"]) * 2.5, 3)))
    if bd.get("count", 0) >= 10:
        defaults["depth_min"] = max(0.08, round(float(bd["p10"]) - 0.04, 3))
        defaults["depth_max"] = min(0.70, max(0.48, round(float(bd["p90"]) * 2.0, 3)))
    return defaults


def get_mep_priors(corpus_path=DEFAULT_CORPUS_PATH):
    """Returns empirical MEP duct & pipe diameter/width priors (in meters) from ingested IFCs."""
    defaults = {
        "duct_dim_median": 0.30,
        "duct_dim_modes": [0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
        "pipe_dim_median": 0.05,
        "pipe_dim_modes": [0.025, 0.050, 0.075, 0.100, 0.150],
    }
    corpus = load_learned_corpus(corpus_path)
    if not corpus:
        return defaults
    dist = corpus.get("distributions", {})
    dd = dist.get("mep_duct_dim_m", {})
    pd = dist.get("mep_pipe_dim_m", {})
    if dd.get("count", 0) >= 5:
        defaults["duct_dim_median"] = round(float(dd["median"]), 3)
        if dd.get("modes"):
            defaults["duct_dim_modes"] = dd["modes"]
    if pd.get("count", 0) >= 5:
        defaults["pipe_dim_median"] = round(float(pd["median"]), 3)
        if pd.get("modes"):
            defaults["pipe_dim_modes"] = pd["modes"]
    return defaults

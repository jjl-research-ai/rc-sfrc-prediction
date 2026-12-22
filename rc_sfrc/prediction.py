"""One validated prediction path shared by GUI, CSV CLI and Python API."""
from functools import lru_cache
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from rc_sfrc.preprocessing import BASE, FIBER, TENSILE, FIXED, complete, sha
from rc_sfrc.assets import require_files

ROOT = Path(__file__).resolve().parents[1]
from rc_sfrc.settings import TARGET_FAMILIES, DEFAULT_TARGET_FAMILY

FAMILIES = TARGET_FAMILIES
TARGETS = ("Vu_kN", "tau_u_MPa")
GROUPS = ("Group1", "Group2")
UNITS = {"Vu_kN": "kN", "tau_u_MPa": "MPa"}
SCOPE = "Research model inference; consult the supplied model metadata for its training scope"


def _choice(value, choices, label):
    if value not in choices:
        raise ValueError(f"{label}: choose one of {', '.join(choices)}.")


def _numeric(d, names, optional=False):
    for name in names:
        if name not in d:
            if not optional:
                raise ValueError(f"Missing required column: {name}")
            d[name] = np.nan
        raw = d[name].map(lambda x: np.nan if isinstance(x, str) and not x.strip() else x)
        if raw.map(lambda x: isinstance(x, (bool, np.bool_))).any():
            raise ValueError(f"{name}: boolean values are not physical measurements.")
        try:
            d[name] = pd.to_numeric(raw, errors="raise").astype(float)
        except (TypeError, ValueError) as ex:
            raise ValueError(f"{name}: enter a number using a decimal point.") from ex
        bad = ~np.isfinite(d[name])
        if optional:
            bad &= d[name].notna()
        if bad.any():
            rows = ", ".join(str(i + 1) for i in np.flatnonzero(bad)[:5])
            raise ValueError(f"{name}: missing or nonfinite value at data row(s) {rows}.")


def validate_base(frame, *, sfrc=False):
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Provide at least one input row.")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column names are not allowed.")
    d = frame.copy().reset_index(drop=True)
    _numeric(d, BASE + (["Vf_pct", "AR"] if sfrc else []))
    for name in ["b_mm", "d_mm", "a_over_d", "fc_MPa"] + (["AR"] if sfrc else []):
        if (d[name] <= 0).any():
            raise ValueError(f"{name} must be greater than zero.")
    for name in ["rho_pct"] + (["Vf_pct"] if sfrc else []):
        if ((d[name] < 0) | (d[name] > 100)).any():
            raise ValueError(f"{name} must be between 0 and 100 (percent, not fraction).")
    if sfrc and (d.a_over_d < 2).any():
        raise ValueError("a_over_d < 2 lies outside SFRC fitted eligibility.")
    return d


def prepare_sfrc(frame, group):
    _choice(group, GROUPS, "group")
    d = validate_base(frame, sfrc=True)
    d["RI"] = d.Vf_pct / 100 * d.AR
    if not np.isfinite(d.RI).all():
        raise ValueError("Computed RI is nonfinite; check Vf_pct and AR.")
    _numeric(d, TENSILE, optional=True)
    for prop, flag in [("fsp_MPa", "fsp_observed"), ("fr_MPa", "fr_observed")]:
        if (d[prop].dropna() <= 0).any():
            raise ValueError(f"{prop} must be positive when supplied; leave missing values blank.")
        d[flag] = d[prop].notna()
        d[prop + "_origin"] = np.where(d[flag], "measured", FIXED[prop]) if group == "Group2" else "not_used"
    if group == "Group2":
        d = complete(d)
    return d


@lru_cache(maxsize=36)
def _load_cached(path, expected_hash):
    try:
        return joblib.load(path)
    except ModuleNotFoundError as ex:
        raise RuntimeError("Missing model dependency. Run: python -m pip install -r requirements.txt") from ex


def _verified_load(path, expected_hash):
    if not path.is_file():
        raise FileNotFoundError(f"Required model not found: {path.name}")
    if sha(path) != expected_hash:
        raise ValueError(f"Model hash mismatch: {path.name}. Restore the original model bundle.")
    return _load_cached(str(path), expected_hash)


def source_model(target, root=ROOT):
    _choice(target, TARGETS, "target")
    root = Path(root)
    require_files(root, ["source_selection/selection_lock.json", f"models/RC_locked_{target}.joblib"])
    lock = json.loads((root / "source_selection/selection_lock.json").read_text(encoding="utf-8"))
    if lock["state"] != "LOCKED" or lock["features"] != BASE:
        raise ValueError("Invalid source selection lock.")
    return _verified_load(root / "models" / f"RC_locked_{target}.joblib", lock["models"][target]), lock


def _outside(d, domain):
    return ["; ".join(name for name, bounds in domain.items()
                      if not bounds["min"] <= row[name] <= bounds["max"])
            for _, row in d.iterrows()]


def rc_reference_columns(frame):
    """Standalone runs may retain an unmodified v1.1 reference CSV."""
    if "fc_MPa" not in frame:
        return frame.rename(columns={"fc_prime_MPa": "fc_MPa"})
    return frame


def predict_source(frame, target="Vu_kN", *, root=ROOT):
    """Evaluate the locked RC pipeline on the five shared physical inputs."""
    require_files(root, ["data/RC.csv"])
    d = validate_base(frame)
    model, lock = source_model(target, root)
    with threadpool_limits(limits=1):
        values = np.asarray(model.predict(d[BASE]), dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Source model produced nonfinite predictions.")
    d["source_pred"] = values
    d["predicted"] = values
    d["target"] = target
    d["output_unit"] = UNITS[target]
    d["source_family"] = lock["selected_families"][target]
    d["source_mode"] = "auto"
    d["model"] = "RC_SOURCE-" + lock["selected_families"][target]
    d["nonpositive_prediction"] = values <= 0
    data_path = Path(root) / "data/RC.csv"
    if sha(data_path) != lock["rc_data_sha256"]:
        raise ValueError("RC data hash mismatch; source ranges cannot be verified.")
    reference = rc_reference_columns(pd.read_csv(data_path))
    domain = {c: {"min": reference[c].min(), "max": reference[c].max()} for c in BASE}
    d["outside_marginal_training_range"] = _outside(d, domain)
    d["model_scope"] = "Locked RC source; descriptive research prediction, not design resistance"
    return d


def predict(frame, family=DEFAULT_TARGET_FAMILY, variant="HTL", group="Group2", target="Vu_kN", *, source_mode="auto", root=ROOT):
    """Predict SFRC response. Manual source_pred overrides are explicit experiments."""
    for value, choices, name in [(family, FAMILIES, "family"), (variant, ("TO", "HTL"), "variant"),
                                 (group, GROUPS, "group"), (target, TARGETS, "target"),
                                 (source_mode, ("auto", "manual"), "source_mode")]:
        _choice(value, choices, name)
    if variant == "TO" and source_mode == "manual":
        raise ValueError("TO does not consume source predictions. Select HTL for manual source input.")
    d = prepare_sfrc(frame, group)
    supplied = "source_pred" in d and d.source_pred.map(lambda x: np.nan if isinstance(x, str) and not x.strip() else x).notna().any()
    if source_mode == "auto" and supplied:
        raise ValueError("source_pred was supplied. Select manual mode or remove that column for automatic prediction.")
    if source_mode == "manual":
        _numeric(d, ["source_pred"])
        if "source_unit" in d and not d.source_unit.eq(UNITS[target]).all():
            raise ValueError(f"source_unit must be {UNITS[target]} for {target}.")
    elif "source_pred" in d:
        d = d.drop(columns=["source_pred"])
    root = Path(root)
    path = root / "deployment/models" / f"{group}_{target}_{variant}_{family}.joblib"
    require_files(root, [str(path.relative_to(root)), "deployment/model_hashes.json"])
    bundle = json.loads((root / "deployment/model_hashes.json").read_text(encoding="utf-8"))
    snap = _verified_load(path, bundle[path.name])
    expected = BASE + FIBER + (TENSILE if group == "Group2" else []) + (["source_pred"] if variant == "HTL" else [])
    if snap["features"] != expected:
        raise ValueError("Saved model feature order does not match its declared configuration.")
    if any(snap["context"][k] != v for k, v in {"target": target, "group": group, "family": family, "variant": variant}.items()):
        raise ValueError("Saved model context does not match the selected configuration.")
    if variant == "HTL":
        source, lock = source_model(target, root)
        if snap["source_sha256"] != lock["models"][target]:
            raise ValueError("Deployment source hash does not match its selection lock.")
        with threadpool_limits(limits=1):
            d["source_pred_auto"] = source.predict(d[BASE])
        if source_mode == "auto":
            d["source_pred"] = d.source_pred_auto
        if not np.isfinite(d.source_pred_auto).all():
            raise ValueError("Source model produced nonfinite predictions.")
        d["source_delta"] = d.source_pred - d.source_pred_auto
        d["source_family"] = lock["selected_families"][target]
        d["source_unit"] = UNITS[target]
        d["source_mode"] = source_mode
        d["source_nonpositive"] = d.source_pred <= 0
    else:
        d = d.drop(columns=[c for c in ("source_pred_auto", "source_delta", "source_unit", "source_nonpositive") if c in d])
        d["source_mode"] = "not_used"
        d["source_family"] = "none"
    matrix = d[snap["features"]].to_numpy(float)
    if not np.isfinite(matrix).all():
        raise ValueError("Model inputs contain nonfinite values after preprocessing.")
    with threadpool_limits(limits=1):
        yp = np.asarray(snap["model"].predict(matrix), dtype=float)
    if not np.isfinite(yp).all():
        raise ValueError("Target model produced nonfinite predictions.")
    d["predicted"] = yp
    d["output_unit"] = UNITS[target]
    d["model"] = variant + "-" + family
    d["group"] = group
    d["target"] = target
    d["nonpositive_prediction"] = yp <= 0
    d["outside_marginal_training_range"] = _outside(d, snap["training_domain"])
    d["manual_source_override"] = source_mode == "manual"
    d["model_scope"] = SCOPE + ("; MANUAL SOURCE OVERRIDE: outside the validated automatic-source protocol" if source_mode == "manual" else "")
    return d

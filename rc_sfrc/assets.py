"""Discover local model files without loading estimators. Inference verifies hashes."""
import json
from pathlib import Path

from rc_sfrc.settings import TARGET_FAMILIES

ROOT = Path(__file__).resolve().parents[1]
MESSAGE = ('Trained models are not included in this source release. '
           'Run python train.py --fit with your data and select the output with --run, '
           'or supply a compatible model bundle. See README.md.')


class MissingAssetsError(FileNotFoundError):
    pass


def require_files(root, paths):
    missing = [name for name in paths if not (Path(root) / name).is_file()]
    if missing:
        raise MissingAssetsError(MESSAGE + ' Missing: ' + ', '.join(missing[:3]))


def _read_metadata(path):
    try:
        obj = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return obj if isinstance(obj, dict) else {}


def available_models(root=ROOT):
    """Return a list of usable file sets by mode, without exposing local paths."""
    root = Path(root)
    lock = _read_metadata(root / 'source_selection/selection_lock.json')
    hashes = _read_metadata(root / 'deployment/model_hashes.json')
    families = lock.get('selected_families')
    models = lock.get('models')
    source = {}
    deployment = []
    for target in ('Vu_kN', 'tau_u_MPa'):
        if (lock.get('state') == 'LOCKED' and isinstance(families, dict)
                and isinstance(families.get(target), str)
                and isinstance(models, dict) and models.get(target)
                and (root / 'models' / f'RC_locked_{target}.joblib').is_file()):
            source[target] = families[target]
        for group in ('Group2', 'Group1'):
            for variant in ('HTL', 'TO'):
                if variant == 'HTL' and target not in source:
                    continue
                for family in TARGET_FAMILIES:
                    name = f'{group}_{target}_{variant}_{family}.joblib'
                    if hashes.get(name) and (root / 'deployment/models' / name).is_file():
                        deployment.append(dict(target=target, group=group,
                                               variant=variant, family=family))
    # predict_source checks the reference table for ranges. HTL uses its RC model directly.
    rc_ready = list(source) if lock.get('rc_data_sha256') and (root / 'data/RC.csv').is_file() else []
    return dict(source_families=source, source_targets=rc_ready, deployments=deployment)


def runtime_ready(root=ROOT):
    """Backward-compatible status for the complete RC and SFRC model set."""
    files = available_models(root)
    return len(files['source_targets']) == 2 and len(files['deployments']) == 8 * len(TARGET_FAMILIES)

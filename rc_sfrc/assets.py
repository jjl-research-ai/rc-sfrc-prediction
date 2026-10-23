"""Availability checks for optional, externally supplied research assets."""
from pathlib import Path
from rc_sfrc.settings import TARGET_FAMILIES

ROOT = Path(__file__).resolve().parents[1]
MESSAGE = ('Datasets and trained models are not included in this source release. '
           'Prediction is unavailable until compatible model files and metadata are supplied. '
           'See README.md for the expected file layout.')


class MissingAssetsError(FileNotFoundError):
    pass


def require_files(root, paths):
    missing = [name for name in paths if not (Path(root) / name).is_file()]
    if missing:
        raise MissingAssetsError(MESSAGE + ' Missing: ' + ', '.join(missing[:3]))


def runtime_ready(root=ROOT):
    paths = ['data/RC.csv', 'source_selection/selection_lock.json', 'deployment/model_hashes.json']
    paths += [f'models/RC_locked_{target}.joblib' for target in ['Vu_kN', 'tau_u_MPa']]
    paths += [f'deployment/models/{group}_{target}_{variant}_{family}.joblib'
              for group in ['Group1', 'Group2'] for target in ['Vu_kN', 'tau_u_MPa']
              for variant in ['TO', 'HTL'] for family in TARGET_FAMILIES]
    return all((Path(root) / path).is_file() for path in paths)

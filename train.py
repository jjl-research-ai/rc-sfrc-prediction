"""Train from CSV measurements or check inputs without fitting. RC also accepts XLSX.

Default: validate data/RC.csv and data/SFRC.csv. Add --fit for training.
Use --evaluate for matched holdouts or --full-study for the full experimental grid.
Use --zenodo-dir DIR --fit for the complete v1.1 study and Tables S28-S30.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from rc_sfrc.prediction import source_model
from rc_sfrc.preprocessing import BASE, sha
from rc_sfrc.settings import TARGET_FAMILIES
from rc_training import train_rc_cei as rc
from sfrc_training.evaluation import validate_evaluation, evaluate
from sfrc_training.inputs import read_beams, read_frozen, rc_folds
from sfrc_training import zenodo
from sfrc_training.modeling import deployment_folds, deploy
from sfrc_training.paired import summarize_pairs

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "sfrc_training/fixed_test_25.json"


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="validate only, without writing or fitting (default)")
    action.add_argument("--fit", action="store_true", help="fit models and save them under a fresh output directory")
    parser.add_argument("--zenodo-dir", type=Path,
                        help="five local Zenodo v1.1 files, full grid and S28-S30 sensitivity refits")
    parser.add_argument("--rc", type=Path, help="RC training CSV or .xlsx Data sheet (default data/RC.csv)")
    parser.add_argument("--sfrc", type=Path, help="SFRC training CSV (default data/SFRC.csv)")
    parser.add_argument("--folds", type=Path, help="optional RC assignments by Record_ID, indexed 0 to 4")
    parser.add_argument("--out", type=Path, help="fresh run folder (default runs/my_models or runs/demo)")
    parser.add_argument("--demo", action="store_true", help="use the two synthetic example files")
    parser.add_argument("--rc-only", action="store_true", help="only train the two RC source models")
    parser.add_argument("--source-run", type=Path,
                        help="reuse trusted RC models and lock instead of training the source models")
    parser.add_argument("--deployment-cv", choices=("auto", "study", "random"), default="auto",
                        help="five-fold tuning for the final SFRC fits (auto uses Study_Key if supplied)")
    parser.add_argument("--workers", type=int, default=1, help="number of parallel SFRC processes")
    parser.add_argument("--seed", type=int, help="seed for fold generation and SFRC splits")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true", help="add matched evaluation (default 25 random holdouts)")
    mode.add_argument("--full-study", action="store_true", help="both protocols, 25 repeats, ten shares, include ET")
    parser.add_argument("--repeats", type=int, help="repeat count for --evaluate")
    parser.add_argument("--shares", nargs="+", type=float, help="training fractions for --evaluate, e.g. 0.5 1.0")
    parser.add_argument("--split-mode", choices=("random", "study", "both"), help="--evaluate protocol")
    parser.add_argument("--with-et", action="store_true", help="include ET in --evaluate, in addition to XGB/RF/GBT")
    args = parser.parse_args(argv)
    if args.zenodo_dir:
        if (args.rc or args.sfrc or args.folds or args.source_run or args.demo or args.rc_only
                or args.evaluate or args.deployment_cv == "random" or args.seed not in (None, 20261017)):
            parser.error("--zenodo-dir selects the study files, full grid, seed and grouped deployment CV.")
        args.full_study = True
        args.rc = args.zenodo_dir / zenodo.RC_FILE
        args.folds = args.zenodo_dir / zenodo.FOLDS
        args.sfrc = args.zenodo_dir / zenodo.SFRC_FILE
    if args.rc_only and (args.source_run or args.sfrc or args.evaluate or args.full_study):
        parser.error("--rc-only cannot be combined with target inputs or evaluation.")
    if args.demo and (args.rc or args.sfrc or args.folds or args.source_run):
        parser.error("Choose --demo or your own inputs.")
    if args.folds and args.source_run:
        parser.error("--source-run reuses fitted models. Omit --folds.")
    if not args.evaluate and any((args.repeats is not None, args.shares, args.split_mode, args.with_et)):
        parser.error("Use --evaluate with --repeats, --shares, --split-mode or --with-et.")
    if args.workers < 1 or (args.repeats is not None and args.repeats < 1):
        parser.error("Workers and repeat counts must be positive integers.")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    if args.shares and (not all(math.isfinite(a) and 0 < a <= 1 for a in args.shares)
                        or args.shares != sorted(set(args.shares))):
        parser.error("Supply unique, increasing training shares in (0, 1].")
    if args.out is None:
        args.out = Path("runs/demo" if args.demo else "runs/my_models")
    if args.demo:
        args.rc = HERE / "examples/RC_example.csv"
        args.sfrc = HERE / "examples/SFRC_example.csv"
    if not args.source_run and not args.rc:
        args.rc = Path("data/RC.csv")
    if args.sfrc is None:
        args.sfrc = Path("data/SFRC.csv")
    return args


def settings(args):
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["workers"] = args.workers
    cfg["families"] = list(TARGET_FAMILIES)
    if args.full_study or args.with_et:
        cfg["families"].append("ET")
    if not args.full_study:
        cfg["availabilities"] = args.shares or [1.0]
        cfg["repeats"] = args.repeats or cfg["repeats"]
        if args.split_mode != "both":
            cfg["split_modes"] = [args.split_mode or "random"]
    cfg["evaluation_requested"] = args.evaluate or args.full_study
    return cfg


def table_bytes(df):
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def prepare_rc(args, cfg):
    beams = read_beams(args.rc, "RC")
    ledger = rc_folds(beams, args.folds, cfg["seed"])
    rule = "Shuffled five-fold KFold" if not args.folds else "Provided Record_ID assignments"
    print(f"RC: {len(beams)} rows. {rule}. Validation sizes: "
          f"{ledger.fold.value_counts().sort_index().tolist()}.")
    if args.fit:
        # Capture estimator versions and parameters only when fitting.
        rc_data, assignment = table_bytes(beams), table_bytes(ledger)
        hashes = [hashlib.sha256(b).hexdigest() for b in (rc_data, assignment)]
        protocol = rc.configuration(hashes)
        protocol.update(origin="RC-only CEI training on user-supplied data" if not args.demo else "Synthetic demo",
                        selection=dict(rc.SELECTION, fold_assignment=rule),
                        fold_seed=cfg["seed"] if not args.folds else None)
        source_kind = "xlsx" if args.rc.suffix.lower() == ".xlsx" else "csv"
        protocol[f"original_{source_kind}_sha256"] = sha(args.rc)
        if args.folds:
            protocol["provided_fold_file_sha256"] = sha(args.folds)
        print("Selecting a separate source for each response by mean five-fold CEI.", flush=True)
        indexed = beams.set_index("Record_ID")[BASE + list(rc.TARGETS)]
        labels = ledger.set_index("Record_ID").loc[indexed.index, "fold"]
        rc.run_training(indexed, labels, protocol, args.out)
        (args.out / "data").mkdir()
        (args.out / "data/RC.csv").write_bytes(rc_data)
        (args.out / "source_selection/tables/RC_fold_assignments.csv").write_bytes(assignment)


def import_source(args):
    """Check a trusted previous run or an archived training folder. Never fit RC here."""
    src = args.source_run
    paths = [src / "source_selection/selection_lock.json", src / "input/source_lock.json"]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise ValueError("No source_selection/selection_lock.json or input/source_lock.json under --source-run.")
    lock = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(lock, dict) or lock.get("state") != "LOCKED" or lock.get("features") != BASE:
        raise ValueError("The supplied source lock has an invalid state or feature order.")
    rule = lock.get("selection_rule")
    if (not isinstance(rule, dict) or rule.get("primary_metric") != "mean_fold_CEI"
            or lock.get("SFRC_labels_used_for_selection") is not False):
        raise ValueError("The source lock must document RC-only selection by mean fold CEI.")
    if not all(isinstance(lock.get(k), dict) for k in ("models", "selected_families")):
        raise ValueError("The source lock requires model hashes and selected families.")
    files = []
    for t in rc.TARGETS:
        p = src / "models" / f"RC_locked_{t}.joblib"
        if (not p.is_file() or sha(p) != lock["models"].get(t)
                or lock["selected_families"].get(t) not in rc.FAMILIES):
            raise ValueError(f"Missing or mismatched locked model for {t}.")
        files.append(p)
    data = args.rc or (src / "data/RC.csv")
    if args.rc or data.is_file():
        if sha(data) == sha(args.sfrc):
            raise ValueError("The RC reference and SFRC training tables are identical.")
        if sha(data) != lock.get("rc_data_sha256"):
            raise ValueError("The supplied RC reference CSV does not match the source lock.")
    else:
        print("No RC reference CSV. SFRC prediction is available after fitting. RC-only prediction requires the matching reference CSV.")
    print("Reusing trusted sources:", lock["selected_families"])
    if args.fit:
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "models").mkdir()
        (args.out / "source_selection").mkdir()
        shutil.copyfile(path, args.out / "source_selection/selection_lock.json")
        for p in files:
            shutil.copyfile(p, args.out / "models" / p.name)
        if data.is_file():
            (args.out / "data").mkdir()
            shutil.copyfile(data, args.out / "data/RC.csv")


def add_source_predictions(df, out):
    frozen = df.copy()
    with threadpool_limits(limits=1):
        for target in rc.TARGETS:
            pipeline, lock = source_model(target, root=out)
            values = np.asarray(pipeline.predict(frozen[BASE]), dtype=float)
            if values.shape != (len(df),) or not np.isfinite(values).all():
                raise ValueError(f"Invalid source predictions for {target}.")
            frozen["__source_" + target] = values
    folder = out / "input"
    folder.mkdir()
    if "selection_lock_sha256" in lock:
        lock["original_selection_lock_sha256"] = lock["selection_lock_sha256"]
    lock = dict(lock, selection_lock_sha256=sha(out / "source_selection/selection_lock.json"))
    rc.write_json(folder / "source_lock.json", lock)
    (folder / "frozen_model_inputs.csv").write_bytes(table_bytes(frozen))
    # The original workflow persisted the completed features and then read
    # them with the standard pandas parser before fitting, including GBT.
    loaded = read_frozen(folder / "frozen_model_inputs.csv")
    for col in ("Record_ID", "Study_Key"):
        if col in frozen and not loaded[col].equals(frozen[col]):
            raise ValueError(f"CSV reload changed {col}.")
    return loaded, lock


def main(argv=None):
    args = parse_args(argv)
    cfg = settings(args)
    out = args.out
    if args.demo:
        print("Synthetic example only. Do not report these predictions as research results.")
    if args.fit and out.exists():
        raise ValueError(f"{out} already exists. Use --out with a new name. No files were replaced.")
    if not args.rc_only:
        if args.rc and (args.rc.resolve() == args.sfrc.resolve()
                        or (args.rc.is_file() and args.sfrc.is_file() and sha(args.rc) == sha(args.sfrc))):
            raise ValueError("Provide separate RC and SFRC training tables with distinct specimens.")
        raw = None
        if args.zenodo_dir:
            zenodo.verify_files(args.zenodo_dir)
            raw = zenodo.measurements(args.zenodo_dir)
            cfg.update(zenodo_record="25509284", zenodo_sha256=zenodo.DIGESTS,
                       deployment_group_column="Reference_ID", evaluation_group_column="Study_Key")
        d = read_beams(args.sfrc, "SFRC", measurements=raw)
        # Figure D1 was fitted with workbook study identifiers. For shuffled
        # grouped CV, relabeling the same groups can change the five folds.
        # All independent holdouts use the original ledger labels instead.
        deploy_data = d if raw is None else d.assign(Study_Key=raw.Reference_ID)
        folds, scheme = deployment_folds(deploy_data, cfg, args.deployment_cv)
        print(f"SFRC: {len(d)} rows. Final-model tuning: five-fold {scheme} CV.")
        if cfg["evaluation_requested"]:
            validate_evaluation(d, cfg)
            n = len(cfg["split_modes"]) * cfg["repeats"] * len(cfg["availabilities"])
            print(f"Preflight passed for {n} outer split/share settings, "
                  f"{len(cfg['families'])*4*n} matched pairs. Evaluation uses a separate inner CV.")
    if args.source_run:
        import_source(args)
    else:
        prepare_rc(args, cfg)
    if not args.fit:
        print("Validation passed. No models were fitted or loaded and no run files were written. Fit dependencies are checked separately at training time.")
        return
    if args.rc_only:
        print(f'RC source run complete. Start the interface with python app.py --run "{out}"')
        return
    frozen, lock = add_source_predictions(d, out)
    cfg.update(source_families=lock["selected_families"], deployment_cv=scheme,
               synthetic_example=args.demo, source_mode="reuse" if args.source_run else "fit",
               sfrc_significant_digits=12, frozen_csv_parser="pandas_default",
               sensitivity_requested=bool(args.zenodo_dir),
               normalized_input_sha256=sha(out / "input/frozen_model_inputs.csv"),
               configuration_sha256=sha(CONFIG))
    cfg["input_xlsx_sha256" if args.zenodo_dir else "input_csv_sha256"] = sha(args.sfrc)
    rc.write_json(out / "run_config.json", cfg)
    print("Tuning and refitting the 24 final SFRC models using all SFRC rows.", flush=True)
    deploy(frozen, cfg, out, folds, scheme, lock)
    print(f'Prediction is ready. Run python app.py --run "{out}"', flush=True)
    if cfg["evaluation_requested"]:
        evaluate(frozen, cfg, out)
        summarize_pairs(out)
        if args.zenodo_dir:
            from sfrc_training.sensitivity import run_sensitivity

            zenodo.verify_schedule(args.zenodo_dir, out / "tables")
            print("Zenodo seeds and assignments verified. Starting S28-S30 refits.", flush=True)
            run_sensitivity(out, args.zenodo_dir, out / "sensitivity")
        print(f"Matched comparisons saved to {out / 'tables/paired_HTL_minus_TO.csv'}")
    rc.write_json(out / "complete.json", dict(state="COMPLETE", deployment_models=24,
                  evaluation=cfg["evaluation_requested"], run_config_sha256=sha(out / "run_config.json")))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        sys.exit(f"Training stopped: {exc}")

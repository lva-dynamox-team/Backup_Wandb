from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import wandb
import yaml
from tqdm import tqdm


# ============================================================
# Utilities
# ============================================================


def load_config(config_path: Path) -> dict:
    """Load and validate the YAML configuration file."""

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config:
        raise ValueError("Configuration file is empty.")

    if not config.get("entity"):
        raise ValueError("Missing 'entity' in configuration.")

    if not config.get("projects"):
        raise ValueError("Missing 'projects' in configuration.")

    return config


def json_default(value: Any):
    """
    Convert non-standard Python/W&B objects into JSON-safe values.
    """

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, Path):
        return str(value)

    return str(value)


def save_json(path: Path, data: Any) -> None:
    """Save data as formatted JSON."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )


def utc_now() -> str:
    """Return current UTC time in ISO format."""

    return datetime.now(
        timezone.utc
    ).isoformat()


# ============================================================
# Manifest
# ============================================================


MANIFEST_COLUMNS = [
    "entity",
    "project",
    "run_id",
    "run_name",
    "metadata_status",
    "config_status",
    "summary_status",
    "history_status",
    "history_method",
    "history_files",
    "status",
    "error",
    "local_path",
    "updated_at",
]


def load_manifest(path: Path) -> pd.DataFrame:
    """
    Load an existing manifest or create an empty one.

    Manifest columns are intentionally stored as object dtype
    because some fields may initially be empty and later receive
    strings, integers, or other scalar values.
    """

    if path.exists():

        df = pd.read_csv(
            path,
            dtype="object",
            keep_default_na=False,
        )

        for column in MANIFEST_COLUMNS:

            if column not in df.columns:
                df[column] = ""

        # Ensure all manifest columns can safely receive
        # strings or other scalar values during updates.
        df = df.astype("object")

        return df

    return pd.DataFrame(
        {
            column: pd.Series(
                dtype="object"
            )
            for column in MANIFEST_COLUMNS
        }
    )


def save_manifest(
    path: Path,
    manifest: pd.DataFrame,
) -> None:
    """Persist the backup manifest."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        path,
        index=False,
    )


def update_manifest(
    manifest: pd.DataFrame,
    row: dict,
) -> pd.DataFrame:
    """
    Update an existing run entry or append a new one.
    """

    # Keep manifest columns flexible enough for strings,
    # numeric values, and empty fields.
    manifest = manifest.astype("object")

    if manifest.empty:

        new_row = pd.DataFrame(
            [row],
            columns=MANIFEST_COLUMNS,
        ).astype("object")

        return new_row

    mask = (
        (manifest["entity"] == row["entity"])
        & (manifest["project"] == row["project"])
        & (manifest["run_id"] == row["run_id"])
    )

    if mask.any():

        index = manifest.index[mask][0]

        for key, value in row.items():
            manifest.at[index, key] = value

        return manifest

    new_row = pd.DataFrame(
        [row],
        columns=MANIFEST_COLUMNS,
    ).astype("object")

    return pd.concat(
        [
            manifest,
            new_row,
        ],
        ignore_index=True,
    )


def already_completed(
    manifest: pd.DataFrame,
    entity: str,
    project: str,
    run_id: str,
) -> bool:
    """
    Return True only when the run has already been fully backed up.
    """

    if manifest.empty:
        return False

    mask = (
        (manifest["entity"] == entity)
        & (manifest["project"] == project)
        & (manifest["run_id"] == run_id)
        & (manifest["status"] == "OK")
    )

    return bool(mask.any())


# ============================================================
# History
# ============================================================


def history_file_count(
    history_dir: Path,
) -> int:
    """Count files stored inside a run history directory."""

    if not history_dir.exists():
        return 0

    return len(
        [
            path
            for path in history_dir.rglob("*")
            if path.is_file()
        ]
    )


def clean_history_directory(
    history_dir: Path,
) -> None:
    """
    Remove files from an incomplete history backup attempt.

    The directory itself is retained.
    """

    if not history_dir.exists():
        return

    files = [
        path
        for path in history_dir.rglob("*")
        if path.is_file()
    ]

    for path in files:
        path.unlink()


def make_history_dataframe_parquet_safe(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert nested values in object columns to JSON strings when
    necessary so that the DataFrame can be stored as Parquet.
    """

    df = df.copy()

    for column in df.columns:

        if df[column].dtype != "object":
            continue

        def convert_value(value):

            if isinstance(
                value,
                (dict, list, tuple),
            ):
                return json.dumps(
                    value,
                    ensure_ascii=False,
                    default=json_default,
                )

            return value

        df[column] = df[column].map(
            convert_value
        )

    return df


def save_history_with_scan(
    run,
    history_dir: Path,
) -> int:
    """
    Retrieve the complete run history using scan_history()
    and save it as Parquet.

    Returns
    -------
    int
        Number of history rows retrieved.
    """

    history_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for row in run.scan_history(
        page_size=1000,
        use_cache=False,
    ):
        rows.append(row)

    if not rows:

        marker = (
            history_dir
            / "EMPTY_HISTORY"
        )

        marker.write_text(
            "This run returned no history rows.\n",
            encoding="utf-8",
        )

        return 0

    df = pd.DataFrame(rows)

    output_path = (
        history_dir
        / "history_scan.parquet"
    )

    try:

        df.to_parquet(
            output_path,
            index=False,
        )

    except Exception:

        safe_df = (
            make_history_dataframe_parquet_safe(
                df
            )
        )

        safe_df.to_parquet(
            output_path,
            index=False,
        )

    return len(df)


def backup_history(
    run,
    history_dir: Path,
) -> tuple[str, int]:
    """
    Backup complete W&B run history.

    First attempts the W&B-native history export.

    If that is unavailable or fails, falls back to
    scan_history().

    Returns
    -------
    tuple[str, int]

        method:
            "wandb_parquet_export"
            or
            "scan_history"

        file_count:
            Number of local history files created.
    """

    history_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Preferred method:
    # W&B native history export
    # ========================================================

    try:

        run.download_history_exports(
            download_dir=history_dir,
            require_complete_history=True,
        )

        count = history_file_count(
            history_dir
        )

        if count > 0:
            return (
                "wandb_parquet_export",
                count,
            )

    except Exception as export_error:

        print(
            f"\n  Native history export unavailable "
            f"for run {run.id}. "
            f"Falling back to scan_history()."
        )

        print(
            f"  Reason: "
            f"{type(export_error).__name__}: "
            f"{export_error}"
        )

    # ========================================================
    # Fallback:
    # complete history through Public API
    # ========================================================

    clean_history_directory(
        history_dir
    )

    save_history_with_scan(
        run,
        history_dir,
    )

    return (
        "scan_history",
        history_file_count(
            history_dir
        ),
    )


# ============================================================
# Run backup
# ============================================================


def backup_run(
    run,
    archive_dir: Path,
    include_metadata: bool,
    include_config: bool,
    include_summary: bool,
    include_history: bool,
) -> dict:
    """
    Backup metadata, config, summary, and history for one run.
    """

    entity = run.entity
    project = run.project
    run_id = run.id

    run_dir = (
        archive_dir
        / "projects"
        / project
        / "runs"
        / run_id
    )

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = {
        "entity": entity,
        "project": project,
        "run_id": run_id,
        "run_name": run.name,
        "metadata_status": "SKIPPED",
        "config_status": "SKIPPED",
        "summary_status": "SKIPPED",
        "history_status": "SKIPPED",
        "history_method": None,
        "history_files": 0,
        "status": "IN_PROGRESS",
        "error": None,
        "local_path": str(run_dir),
        "updated_at": utc_now(),
    }

    current_stage = "initialization"

    try:

        # ====================================================
        # Metadata
        # ====================================================

        if include_metadata:

            current_stage = "metadata"

            metadata = {
                "entity": run.entity,
                "project": run.project,
                "run_id": run.id,
                "run_name": run.name,
                "state": run.state,
                "created_at": getattr(
                    run,
                    "created_at",
                    None,
                ),
                "updated_at": getattr(
                    run,
                    "updated_at",
                    None,
                ),
                "group": getattr(
                    run,
                    "group",
                    None,
                ),
                "job_type": getattr(
                    run,
                    "job_type",
                    None,
                ),
                "tags": list(
                    getattr(
                        run,
                        "tags",
                        [],
                    )
                    or []
                ),
                "notes": getattr(
                    run,
                    "notes",
                    None,
                ),
                "url": run.url,
                "sweep_name": getattr(
                    run,
                    "sweep_name",
                    None,
                ),
                "user": getattr(
                    run,
                    "user",
                    None,
                ),
                "wandb_metadata": getattr(
                    run,
                    "metadata",
                    None,
                ),
            }

            save_json(
                run_dir
                / "metadata.json",
                metadata,
            )

            result[
                "metadata_status"
            ] = "OK"

        # ====================================================
        # Config
        # ====================================================

        if include_config:

            current_stage = "config"

            config_data = dict(
                run.config or {}
            )

            save_json(
                run_dir
                / "config.json",
                config_data,
            )

            result[
                "config_status"
            ] = "OK"

        # ====================================================
        # Summary
        # ====================================================

        if include_summary:

            current_stage = "summary"

            summary_obj = run.summary

            # ------------------------------------------------
            # IMPORTANT:
            #
            # W&B run.summary is not necessarily a normal dict.
            # Accessing it using dict(run.summary) may force
            # lazy decoding of individual summary items and
            # may fail for some stored objects.
            #
            # For backup purposes, prefer W&B's raw JSON
            # representation whenever available.
            # ------------------------------------------------

            if hasattr(
                summary_obj,
                "_json_dict",
            ):
                summary_data = dict(
                    summary_obj._json_dict
                )

            else:
                summary_data = dict(
                    summary_obj or {}
                )

            save_json(
                run_dir
                / "summary.json",
                summary_data,
            )

            result[
                "summary_status"
            ] = "OK"

        # ====================================================
        # History
        # ====================================================

        if include_history:

            current_stage = "history"

            history_dir = (
                run_dir
                / "history"
            )

            (
                method,
                file_count,
            ) = backup_history(
                run,
                history_dir,
            )

            result[
                "history_status"
            ] = "OK"

            result[
                "history_method"
            ] = method

            result[
                "history_files"
            ] = file_count

        # ====================================================
        # Run completed
        # ====================================================

        current_stage = "complete"

        result["status"] = "OK"

    except Exception as exc:

        result["status"] = "FAILED"

        result["error"] = (
            f"[{current_stage}] "
            f"{type(exc).__name__}: "
            f"{exc}"
        )

    result["updated_at"] = utc_now()

    return result


# ============================================================
# Main
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Backup W&B run metadata, configs, summaries, "
            "and complete metric histories."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "config/config.yaml"
        ),
        help=(
            "Path to configuration file "
            "(default: config/config.yaml)."
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Maximum number of runs to process "
            "during this execution. "
            "Useful for testing."
        ),
    )

    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help=(
            "Process only one project listed "
            "in config/config.yaml."
        ),
    )

    args = parser.parse_args()

    # ========================================================
    # Configuration
    # ========================================================

    config = load_config(
        args.config
    )

    entity = config["entity"]

    projects = config[
        "projects"
    ]

    if args.project:

        if args.project not in projects:

            raise ValueError(
                f"Project '{args.project}' "
                "is not listed in "
                "config/config.yaml."
            )

        projects = [
            args.project
        ]

    archive_dir = Path(
        config.get(
            "archive_dir",
            "wandb_archive",
        )
    )

    backup_config = config.get(
        "backup",
        {},
    )

    include_metadata = (
        backup_config.get(
            "metadata",
            True,
        )
    )

    include_config = (
        backup_config.get(
            "config",
            True,
        )
    )

    include_summary = (
        backup_config.get(
            "summary",
            True,
        )
    )

    include_history = (
        backup_config.get(
            "history",
            True,
        )
    )

    # ========================================================
    # Manifest
    # ========================================================

    manifest_path = (
        archive_dir
        / "manifests"
        / "runs_backup_manifest.csv"
    )

    manifest = load_manifest(
        manifest_path
    )

    # ========================================================
    # Startup information
    # ========================================================

    print("=" * 72)
    print(
        "W&B PROJECT ARCHIVER — RUN BACKUP"
    )
    print("=" * 72)

    print(
        f"Entity: {entity}"
    )

    print(
        f"Projects: {len(projects)}"
    )

    print(
        f"Archive directory: "
        f"{archive_dir}"
    )

    if args.limit:

        print(
            f"Test limit: "
            f"{args.limit} runs"
        )

    print(
        "\nBackup contents:"
    )

    print(
        f"  Metadata: {include_metadata}"
    )

    print(
        f"  Config:   {include_config}"
    )

    print(
        f"  Summary:  {include_summary}"
    )

    print(
        f"  History:  {include_history}"
    )

    print(
        "\nREAD-ONLY W&B ACCESS"
    )

    print(
        "No W&B runs or artifacts "
        "will be deleted."
    )

    # ========================================================
    # API
    # ========================================================

    api = wandb.Api(
        timeout=60
    )

    processed_this_execution = 0

    # ========================================================
    # Backup loop
    # ========================================================

    try:

        for project in projects:

            print("\n")
            print("#" * 72)

            print(
                f"PROJECT: "
                f"{entity}/{project}"
            )

            print("#" * 72)

            runs = api.runs(
                f"{entity}/{project}"
            )

            progress = tqdm(
                runs,
                desc=(
                    f"Backup "
                    f"[{project}]"
                ),
                unit="run",
            )

            for run in progress:

                # --------------------------------------------
                # Stop after requested number of NEW attempts
                # --------------------------------------------

                if (
                    args.limit is not None
                    and
                    processed_this_execution
                    >= args.limit
                ):

                    print(
                        "\nRun limit reached."
                    )

                    save_manifest(
                        manifest_path,
                        manifest,
                    )

                    print(
                        "Partial backup "
                        "completed safely."
                    )

                    return

                # --------------------------------------------
                # Resume support
                # --------------------------------------------

                if already_completed(
                    manifest=manifest,
                    entity=entity,
                    project=project,
                    run_id=run.id,
                ):
                    continue

                # --------------------------------------------
                # Backup one run
                # --------------------------------------------

                result = backup_run(
                    run=run,
                    archive_dir=archive_dir,
                    include_metadata=(
                        include_metadata
                    ),
                    include_config=(
                        include_config
                    ),
                    include_summary=(
                        include_summary
                    ),
                    include_history=(
                        include_history
                    ),
                )

                # --------------------------------------------
                # Manifest update
                # --------------------------------------------

                manifest = (
                    update_manifest(
                        manifest,
                        result,
                    )
                )

                # Save after EVERY run.
                #
                # If the process crashes or is interrupted,
                # everything completed up to this point remains
                # registered.

                save_manifest(
                    manifest_path,
                    manifest,
                )

                processed_this_execution += 1

                progress.set_postfix(
                    status=result[
                        "status"
                    ]
                )

        # ====================================================
        # Final report
        # ====================================================

        print("\n")
        print("=" * 72)
        print(
            "RUN BACKUP COMPLETE"
        )
        print("=" * 72)

        total_ok = int(
            (
                manifest["status"]
                == "OK"
            ).sum()
        )

        total_failed = int(
            (
                manifest["status"]
                == "FAILED"
            ).sum()
        )

        print(
            f"Successfully backed up: "
            f"{total_ok:,}"
        )

        print(
            f"Failed:                 "
            f"{total_failed:,}"
        )

        print(
            f"\nManifest: "
            f"{manifest_path}"
        )

    # ========================================================
    # Safe interruption
    # ========================================================

    except KeyboardInterrupt:

        save_manifest(
            manifest_path,
            manifest,
        )

        print(
            "\nBackup interrupted "
            "by user."
        )

        print(
            "Progress has been saved "
            "to the manifest."
        )

        sys.exit(130)


if __name__ == "__main__":
    main()
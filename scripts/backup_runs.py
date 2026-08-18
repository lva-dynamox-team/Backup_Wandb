from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import uuid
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
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, Path):
        return str(value)

    return str(value)


def save_json(path: Path, data: Any) -> None:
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
    return datetime.now(
        timezone.utc
    ).isoformat()


def directory_size(path: Path) -> int:
    if not path.exists():
        return 0

    total = 0

    for file_path in path.rglob("*"):
        if file_path.is_file():
            try:
                total += file_path.stat().st_size
            except OSError:
                pass

    return total


def parse_int(value, default=0) -> int:
    try:
        if value in ("", None):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def is_true(value) -> bool:
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
    }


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
    "backup_bytes",

    "drive_status",
    "verification_status",
    "drive_path",
    "batch_id",
    "transfer_error",
    "transferred_at",

    "local_removed",
    "updated_at",
]


def load_manifest(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(
            path,
            dtype="object",
            keep_default_na=False,
        )

        for column in MANIFEST_COLUMNS:
            if column not in df.columns:
                df[column] = ""

        return df.astype("object")

    return pd.DataFrame(
        {
            column: pd.Series(dtype="object")
            for column in MANIFEST_COLUMNS
        }
    )


def save_manifest(
    path: Path,
    manifest: pd.DataFrame,
) -> None:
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
    manifest = manifest.astype("object")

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
        [manifest, new_row],
        ignore_index=True,
    )


def should_skip_wandb_backup(
    manifest: pd.DataFrame,
    entity: str,
    project: str,
    run_id: str,
    transfer_enabled: bool,
) -> bool:
    """
    Skip downloading from W&B when:

    1. the run is already verified on Drive, OR
    2. it already exists locally and is waiting for transfer.
    """

    if manifest.empty:
        return False

    mask = (
        (manifest["entity"] == entity)
        & (manifest["project"] == project)
        & (manifest["run_id"] == run_id)
    )

    if not mask.any():
        return False

    row = manifest.loc[mask].iloc[0]

    if row["status"] != "OK":
        return False

    if not transfer_enabled:
        return True

    if row["drive_status"] == "VERIFIED":
        return True

    local_path = Path(str(row["local_path"]))

    if local_path.exists():
        return True

    # Local backup disappeared and remote was never verified.
    # Re-download it from W&B.
    return False


# ============================================================
# History
# ============================================================


def history_file_count(
    history_dir: Path,
) -> int:
    if not history_dir.exists():
        return 0

    return sum(
        1
        for path in history_dir.rglob("*")
        if path.is_file()
    )


def clean_history_directory(
    history_dir: Path,
) -> None:
    if not history_dir.exists():
        return

    for path in history_dir.rglob("*"):
        if path.is_file():
            path.unlink()


def make_history_dataframe_parquet_safe(
    df: pd.DataFrame,
) -> pd.DataFrame:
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
            make_history_dataframe_parquet_safe(df)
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
    history_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Preferred W&B Parquet export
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
            f"for run {run.id}."
        )

        print(
            f"  Falling back to scan_history(): "
            f"{type(export_error).__name__}: "
            f"{export_error}"
        )

    clean_history_directory(
        history_dir
    )

    save_history_with_scan(
        run,
        history_dir,
    )

    return (
        "scan_history",
        history_file_count(history_dir),
    )


# ============================================================
# One-run backup
# ============================================================


def backup_run(
    run,
    archive_dir: Path,
    include_metadata: bool,
    include_config: bool,
    include_summary: bool,
    include_history: bool,
) -> dict:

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
        "history_method": "",
        "history_files": 0,

        "status": "IN_PROGRESS",
        "error": "",

        "local_path": str(run_dir),
        "backup_bytes": 0,

        "drive_status": "",
        "verification_status": "",
        "drive_path": "",
        "batch_id": "",
        "transfer_error": "",
        "transferred_at": "",

        "local_removed": False,
        "updated_at": utc_now(),
    }

    current_stage = "initialization"

    try:

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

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
                run_dir / "metadata.json",
                metadata,
            )

            result["metadata_status"] = "OK"

        # ----------------------------------------------------
        # Config
        # ----------------------------------------------------

        if include_config:
            current_stage = "config"

            save_json(
                run_dir / "config.json",
                dict(run.config or {}),
            )

            result["config_status"] = "OK"

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        if include_summary:
            current_stage = "summary"

            summary_obj = run.summary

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
                run_dir / "summary.json",
                summary_data,
            )

            result["summary_status"] = "OK"

        # ----------------------------------------------------
        # History
        # ----------------------------------------------------

        if include_history:
            current_stage = "history"

            history_dir = (
                run_dir / "history"
            )

            (
                method,
                file_count,
            ) = backup_history(
                run,
                history_dir,
            )

            result["history_status"] = "OK"
            result["history_method"] = method
            result["history_files"] = file_count

        # ----------------------------------------------------
        # Complete
        # ----------------------------------------------------

        result["backup_bytes"] = (
            directory_size(run_dir)
        )

        result["status"] = "OK"

    except Exception as exc:
        result["status"] = "FAILED"

        result["error"] = (
            f"[{current_stage}] "
            f"{type(exc).__name__}: {exc}"
        )

    result["updated_at"] = utc_now()

    return result


# ============================================================
# rclone
# ============================================================


def ensure_rclone_available() -> None:
    if shutil.which("rclone") is None:
        raise RuntimeError(
            "rclone was not found in PATH."
        )


def run_command(
    command: list[str],
    description: str,
) -> bool:
    print(f"\n{description}")
    print(" ".join(command))

    result = subprocess.run(
        command,
        check=False,
    )

    return result.returncode == 0


def remote_path(
    remote: str,
    root: str,
    *parts: str,
) -> str:
    components = []

    if root.strip("/"):
        components.append(
            root.strip("/")
        )

    for part in parts:
        part = str(part).strip("/")

        if part:
            components.append(part)

    path = "/".join(components)

    return f"{remote}:{path}"


# ============================================================
# Pending local runs
# ============================================================


def pending_local_indices(
    manifest: pd.DataFrame,
    allowed_projects: list[str],
) -> list[int]:

    indices = []

    for index, row in manifest.iterrows():

        if row["project"] not in allowed_projects:
            continue

        if row["status"] != "OK":
            continue

        if row["drive_status"] == "VERIFIED":
            continue

        if is_true(row["local_removed"]):
            continue

        local_path = Path(
            str(row["local_path"])
        )

        if local_path.exists():
            indices.append(index)

    return indices


def get_run_bytes(
    manifest: pd.DataFrame,
    index: int,
) -> int:

    value = parse_int(
        manifest.at[
            index,
            "backup_bytes",
        ]
    )

    if value > 0:
        return value

    local_path = Path(
        str(
            manifest.at[
                index,
                "local_path",
            ]
        )
    )

    value = directory_size(
        local_path
    )

    manifest.at[
        index,
        "backup_bytes",
    ] = value

    return value


def select_batch(
    manifest: pd.DataFrame,
    pending_indices: list[int],
    max_bytes: int,
    max_runs: int,
) -> list[int]:

    selected = []
    selected_bytes = 0

    for index in pending_indices:

        size = get_run_bytes(
            manifest,
            index,
        )

        if selected:

            if len(selected) >= max_runs:
                break

            if (
                selected_bytes + size
                > max_bytes
            ):
                break

        selected.append(index)
        selected_bytes += size

    return selected


def pending_totals(
    manifest: pd.DataFrame,
    indices: list[int],
) -> tuple[int, int]:

    total_bytes = sum(
        get_run_bytes(
            manifest,
            index,
        )
        for index in indices
    )

    return (
        len(indices),
        total_bytes,
    )


# ============================================================
# rclone file list
# ============================================================


def build_files_from_list(
    manifest: pd.DataFrame,
    indices: list[int],
    archive_dir: Path,
    output_path: Path,
) -> tuple[int, int]:

    source_root = (
        archive_dir / "projects"
    ).resolve()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    relative_files = []
    total_bytes = 0

    for index in indices:

        run_dir = Path(
            str(
                manifest.at[
                    index,
                    "local_path",
                ]
            )
        ).resolve()

        try:
            run_dir.relative_to(
                source_root
            )

        except ValueError as exc:
            raise RuntimeError(
                f"Run directory is outside archive root: "
                f"{run_dir}"
            ) from exc

        for file_path in sorted(
            run_dir.rglob("*")
        ):

            if not file_path.is_file():
                continue

            relative = (
                file_path
                .relative_to(source_root)
                .as_posix()
            )

            relative_files.append(
                relative
            )

            total_bytes += (
                file_path.stat().st_size
            )

    output_path.write_text(
        "\n".join(relative_files) + "\n",
        encoding="utf-8",
    )

    return (
        len(relative_files),
        total_bytes,
    )


# ============================================================
# Upload manifest
# ============================================================


def upload_manifest_copy(
    manifest_path: Path,
    drive_remote: str,
    drive_root: str,
) -> bool:

    destination = remote_path(
        drive_remote,
        drive_root,
        "manifests",
        "runs_backup_manifest.csv",
    )

    return run_command(
        [
            "rclone",
            "copyto",
            str(manifest_path),
            destination,
        ],
        "Uploading run manifest to Google Drive...",
    )


# ============================================================
# Transfer one batch
# ============================================================


def transfer_batch(
    manifest: pd.DataFrame,
    indices: list[int],
    archive_dir: Path,
    manifest_path: Path,
    drive_remote: str,
    drive_root: str,
    verify_remote: bool,
    remove_local: bool,
) -> pd.DataFrame:

    if not indices:
        return manifest

    batch_id = (
        "runs_"
        + datetime.now().strftime(
            "%Y%m%d_%H%M%S"
        )
        + "_"
        + uuid.uuid4().hex[:6]
    )

    lists_dir = (
        archive_dir
        / "manifests"
        / "transfer_lists"
    )

    files_from = (
        lists_dir
        / f"{batch_id}.txt"
    )

    file_count, total_bytes = (
        build_files_from_list(
            manifest=manifest,
            indices=indices,
            archive_dir=archive_dir,
            output_path=files_from,
        )
    )

    print("\n")
    print("=" * 72)
    print("RUN TRANSFER BATCH")
    print("=" * 72)

    print(
        f"Batch:       {batch_id}"
    )

    print(
        f"Runs:        {len(indices):,}"
    )

    print(
        f"Files:       {file_count:,}"
    )

    print(
        f"Size:        "
        f"{total_bytes / (1024 ** 3):.3f} GB"
    )

    source_root = (
        archive_dir / "projects"
    )

    destination_root = remote_path(
        drive_remote,
        drive_root,
        "projects",
    )

    # --------------------------------------------------------
    # Upload
    # --------------------------------------------------------

    upload_ok = run_command(
        [
            "rclone",
            "copy",
            str(source_root),
            destination_root,
            "--files-from-raw",
            str(files_from),
            "--progress",
        ],
        "Uploading batch to Google Drive...",
    )

    if not upload_ok:

        for index in indices:
            manifest.at[
                index,
                "drive_status",
            ] = "UPLOAD_FAILED"

            manifest.at[
                index,
                "batch_id",
            ] = batch_id

            manifest.at[
                index,
                "transfer_error",
            ] = "rclone copy failed"

        save_manifest(
            manifest_path,
            manifest,
        )

        print(
            "\nUpload failed. "
            "Local files were NOT removed."
        )

        return manifest

    # --------------------------------------------------------
    # Verification
    # --------------------------------------------------------

    if not verify_remote:
        raise RuntimeError(
            "Remote verification is disabled. "
            "For safety, this run backup workflow "
            "requires verify_remote: true."
        )

    verification_ok = run_command(
        [
            "rclone",
            "check",
            str(source_root),
            destination_root,
            "--files-from-raw",
            str(files_from),
            "--one-way",
        ],
        "Verifying uploaded batch...",
    )

    if not verification_ok:

        for index in indices:
            manifest.at[
                index,
                "drive_status",
            ] = "UPLOADED"

            manifest.at[
                index,
                "verification_status",
            ] = "FAILED"

            manifest.at[
                index,
                "batch_id",
            ] = batch_id

            manifest.at[
                index,
                "transfer_error",
            ] = "rclone check failed"

        save_manifest(
            manifest_path,
            manifest,
        )

        print(
            "\nVerification failed. "
            "Local files were NOT removed."
        )

        return manifest

    # --------------------------------------------------------
    # Mark verified
    # --------------------------------------------------------

    for index in indices:

        project = str(
            manifest.at[
                index,
                "project",
            ]
        )

        run_id = str(
            manifest.at[
                index,
                "run_id",
            ]
        )

        manifest.at[
            index,
            "drive_status",
        ] = "VERIFIED"

        manifest.at[
            index,
            "verification_status",
        ] = "OK"

        manifest.at[
            index,
            "batch_id",
        ] = batch_id

        manifest.at[
            index,
            "transfer_error",
        ] = ""

        manifest.at[
            index,
            "transferred_at",
        ] = utc_now()

        manifest.at[
            index,
            "drive_path",
        ] = remote_path(
            drive_remote,
            drive_root,
            "projects",
            project,
            "runs",
            run_id,
        )

        manifest.at[
            index,
            "updated_at",
        ] = utc_now()

    save_manifest(
        manifest_path,
        manifest,
    )

    # Store the verified manifest remotely BEFORE deleting local data.
    manifest_uploaded = (
        upload_manifest_copy(
            manifest_path,
            drive_remote,
            drive_root,
        )
    )

    if not manifest_uploaded:

        print(
            "\nWARNING: Data was verified on Drive, "
            "but the manifest upload failed."
        )

        print(
            "Local files will be kept for safety."
        )

        return manifest

    # --------------------------------------------------------
    # Remove local verified runs
    # --------------------------------------------------------

    if remove_local:

        for index in indices:

            run_dir = Path(
                str(
                    manifest.at[
                        index,
                        "local_path",
                    ]
                )
            )

            if run_dir.exists():
                shutil.rmtree(
                    run_dir
                )

            manifest.at[
                index,
                "local_removed",
            ] = True

            manifest.at[
                index,
                "updated_at",
            ] = utc_now()

        save_manifest(
            manifest_path,
            manifest,
        )

        # Update the remote manifest again with local_removed=True.
        upload_manifest_copy(
            manifest_path,
            drive_remote,
            drive_root,
        )

    print(
        "\nBatch successfully uploaded "
        "and verified."
    )

    if remove_local:
        print(
            "Verified local run files removed."
        )

    return manifest


# ============================================================
# Flush pending batches
# ============================================================


def flush_pending(
    manifest: pd.DataFrame,
    archive_dir: Path,
    manifest_path: Path,
    allowed_projects: list[str],
    drive_remote: str,
    drive_root: str,
    verify_remote: bool,
    remove_local: bool,
    batch_size_bytes: int,
    max_runs: int,
    force: bool,
) -> pd.DataFrame:

    while True:

        pending = pending_local_indices(
            manifest,
            allowed_projects,
        )

        if not pending:
            return manifest

        count, total_bytes = (
            pending_totals(
                manifest,
                pending,
            )
        )

        if not force:

            if (
                count < max_runs
                and
                total_bytes < batch_size_bytes
            ):
                return manifest

        selected = select_batch(
            manifest=manifest,
            pending_indices=pending,
            max_bytes=batch_size_bytes,
            max_runs=max_runs,
        )

        if not selected:
            return manifest

        manifest = transfer_batch(
            manifest=manifest,
            indices=selected,
            archive_dir=archive_dir,
            manifest_path=manifest_path,
            drive_remote=drive_remote,
            drive_root=drive_root,
            verify_remote=verify_remote,
            remove_local=remove_local,
        )

        # If transfer failed, do not loop forever.
        if any(
            manifest.at[
                index,
                "drive_status",
            ] != "VERIFIED"
            for index in selected
        ):
            return manifest


# ============================================================
# Cleanup already-verified local copies
# ============================================================


def cleanup_verified_local_runs(
    manifest: pd.DataFrame,
    manifest_path: Path,
    remove_local: bool,
) -> pd.DataFrame:

    if not remove_local:
        return manifest

    changed = False

    for index, row in manifest.iterrows():

        if row["drive_status"] != "VERIFIED":
            continue

        if is_true(
            row["local_removed"]
        ):
            continue

        local_path = Path(
            str(row["local_path"])
        )

        if local_path.exists():
            shutil.rmtree(
                local_path
            )

        manifest.at[
            index,
            "local_removed",
        ] = True

        manifest.at[
            index,
            "updated_at",
        ] = utc_now()

        changed = True

    if changed:
        save_manifest(
            manifest_path,
            manifest,
        )

    return manifest


# ============================================================
# Main
# ============================================================


def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Backup W&B run metadata, config, summary and "
            "history, transfer batches to Google Drive, "
            "verify them, and safely release local space."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "config/config.yaml"
        ),
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Maximum number of NEW W&B runs to download "
            "during this execution."
        ),
    )

    parser.add_argument(
        "--project",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Config
    # --------------------------------------------------------

    config = load_config(
        args.config
    )

    entity = config["entity"]
    projects = config["projects"]

    if args.project:

        if args.project not in projects:
            raise ValueError(
                f"Project '{args.project}' is not "
                "listed in config/config.yaml."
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

    include_metadata = backup_config.get(
        "metadata",
        True,
    )

    include_config = backup_config.get(
        "config",
        True,
    )

    include_summary = backup_config.get(
        "summary",
        True,
    )

    include_history = backup_config.get(
        "history",
        True,
    )

    transfer_config = config.get(
        "transfer",
        {},
    )

    transfer_enabled = transfer_config.get(
        "upload_to_drive",
        False,
    )

    drive_remote = transfer_config.get(
        "drive_remote",
        "gdrive",
    )

    drive_root = transfer_config.get(
        "drive_path",
        "WandB_Backup",
    )

    verify_remote = transfer_config.get(
        "verify_remote",
        True,
    )

    remove_local = transfer_config.get(
        "remove_local_after_verification",
        True,
    )

    runs_transfer = transfer_config.get(
        "runs",
        {},
    )

    batch_size_gb = float(
        runs_transfer.get(
            "batch_size_gb",
            2,
        )
    )

    max_runs = int(
        runs_transfer.get(
            "max_runs_per_batch",
            500,
        )
    )

    batch_size_bytes = int(
        batch_size_gb
        * 1024 ** 3
    )

    if (
        remove_local
        and not verify_remote
    ):
        raise ValueError(
            "remove_local_after_verification=true "
            "requires verify_remote=true."
        )

    if transfer_enabled:
        ensure_rclone_available()

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest_path = (
        archive_dir
        / "manifests"
        / "runs_backup_manifest.csv"
    )

    manifest = load_manifest(
        manifest_path
    )

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    print("=" * 72)
    print(
        "W&B PROJECT ARCHIVER — RUN BACKUP + DRIVE TRANSFER"
    )
    print("=" * 72)

    print(
        f"Entity: {entity}"
    )

    print(
        f"Projects: {len(projects)}"
    )

    print(
        f"Archive directory: {archive_dir}"
    )

    print(
        f"Drive transfer: {transfer_enabled}"
    )

    if transfer_enabled:

        print(
            f"Drive destination: "
            f"{drive_remote}:{drive_root}"
        )

        print(
            f"Run batch limit: "
            f"{batch_size_gb:g} GB "
            f"or {max_runs:,} runs"
        )

        print(
            f"Remote verification: "
            f"{verify_remote}"
        )

        print(
            f"Remove verified local copies: "
            f"{remove_local}"
        )

    if args.limit:
        print(
            f"Test limit: "
            f"{args.limit} new runs"
        )

    print(
        "\nNo W&B data will be deleted."
    )

    # --------------------------------------------------------
    # Clean any safely verified leftovers
    # --------------------------------------------------------

    manifest = cleanup_verified_local_runs(
        manifest=manifest,
        manifest_path=manifest_path,
        remove_local=remove_local,
    )

    # --------------------------------------------------------
    # IMPORTANT:
    # Upload runs already downloaded by previous executions.
    #
    # This includes your original 5 test runs.
    # --------------------------------------------------------

    if transfer_enabled:

        existing_pending = (
            pending_local_indices(
                manifest,
                projects,
            )
        )

        if existing_pending:

            print(
                f"\nFound "
                f"{len(existing_pending):,} "
                f"existing local run(s) awaiting Drive transfer."
            )

            manifest = flush_pending(
                manifest=manifest,
                archive_dir=archive_dir,
                manifest_path=manifest_path,
                allowed_projects=projects,
                drive_remote=drive_remote,
                drive_root=drive_root,
                verify_remote=verify_remote,
                remove_local=remove_local,
                batch_size_bytes=batch_size_bytes,
                max_runs=max_runs,
                force=True,
            )

    # --------------------------------------------------------
    # W&B API
    # --------------------------------------------------------

    api = wandb.Api(
        timeout=60
    )

    processed_this_execution = 0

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
                desc=f"Backup [{project}]",
                unit="run",
            )

            for run in progress:

                # --------------------------------------------
                # Limit reached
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

                    if transfer_enabled:

                        print(
                            "Flushing remaining local runs "
                            "to Drive..."
                        )

                        manifest = flush_pending(
                            manifest=manifest,
                            archive_dir=archive_dir,
                            manifest_path=manifest_path,
                            allowed_projects=projects,
                            drive_remote=drive_remote,
                            drive_root=drive_root,
                            verify_remote=verify_remote,
                            remove_local=remove_local,
                            batch_size_bytes=batch_size_bytes,
                            max_runs=max_runs,
                            force=True,
                        )

                    save_manifest(
                        manifest_path,
                        manifest,
                    )

                    print(
                        "\nPartial backup completed safely."
                    )

                    return

                # --------------------------------------------
                # Resume
                # --------------------------------------------

                if should_skip_wandb_backup(
                    manifest=manifest,
                    entity=entity,
                    project=project,
                    run_id=run.id,
                    transfer_enabled=transfer_enabled,
                ):
                    continue

                # --------------------------------------------
                # Backup
                # --------------------------------------------

                result = backup_run(
                    run=run,
                    archive_dir=archive_dir,
                    include_metadata=include_metadata,
                    include_config=include_config,
                    include_summary=include_summary,
                    include_history=include_history,
                )

                manifest = update_manifest(
                    manifest,
                    result,
                )

                save_manifest(
                    manifest_path,
                    manifest,
                )

                processed_this_execution += 1

                progress.set_postfix(
                    status=result["status"]
                )

                # --------------------------------------------
                # Transfer if threshold reached
                # --------------------------------------------

                if (
                    transfer_enabled
                    and
                    result["status"] == "OK"
                ):

                    manifest = flush_pending(
                        manifest=manifest,
                        archive_dir=archive_dir,
                        manifest_path=manifest_path,
                        allowed_projects=projects,
                        drive_remote=drive_remote,
                        drive_root=drive_root,
                        verify_remote=verify_remote,
                        remove_local=remove_local,
                        batch_size_bytes=batch_size_bytes,
                        max_runs=max_runs,
                        force=False,
                    )

        # ----------------------------------------------------
        # Final partial batch
        # ----------------------------------------------------

        if transfer_enabled:

            print(
                "\nFlushing final run batch..."
            )

            manifest = flush_pending(
                manifest=manifest,
                archive_dir=archive_dir,
                manifest_path=manifest_path,
                allowed_projects=projects,
                drive_remote=drive_remote,
                drive_root=drive_root,
                verify_remote=verify_remote,
                remove_local=remove_local,
                batch_size_bytes=batch_size_bytes,
                max_runs=max_runs,
                force=True,
            )

        # ----------------------------------------------------
        # Summary
        # ----------------------------------------------------

        save_manifest(
            manifest_path,
            manifest,
        )

        total_ok = int(
            (
                manifest["status"]
                == "OK"
            ).sum()
        )

        total_verified = int(
            (
                manifest["drive_status"]
                == "VERIFIED"
            ).sum()
        )

        total_failed = int(
            (
                manifest["status"]
                == "FAILED"
            ).sum()
        )

        print("\n")
        print("=" * 72)
        print("RUN BACKUP COMPLETE")
        print("=" * 72)

        print(
            f"Backed up:        "
            f"{total_ok:,}"
        )

        print(
            f"Drive verified:   "
            f"{total_verified:,}"
        )

        print(
            f"Backup failures:  "
            f"{total_failed:,}"
        )

        print(
            f"\nManifest: "
            f"{manifest_path}"
        )

    except KeyboardInterrupt:

        save_manifest(
            manifest_path,
            manifest,
        )

        print(
            "\nBackup interrupted by user."
        )

        print(
            "Local files and manifest were preserved."
        )

        print(
            "Run the same command again to resume."
        )

        sys.exit(130)


if __name__ == "__main__":
    main()
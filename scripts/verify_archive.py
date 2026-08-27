from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

import pandas as pd
import yaml


# ============================================================
# Constants
# ============================================================


RUN_KEY = ["entity", "project", "run_id"]
ARTIFACT_KEY = ["qualified_name"]

RUN_MANIFEST_REQUIRED = {
    "entity",
    "project",
    "run_id",
    "metadata_status",
    "config_status",
    "summary_status",
    "history_status",
    "history_files",
    "status",
    "backup_bytes",
    "drive_status",
    "verification_status",
    "drive_path",
    "local_removed",
}

ARTIFACT_MANIFEST_REQUIRED = {
    "entity",
    "project",
    "artifact_type",
    "collection",
    "version",
    "qualified_name",
    "digest",
    "inventory_size_bytes",
    "inventory_file_count",
    "local_payload_bytes",
    "local_file_count",
    "download_status",
    "local_verification_status",
    "drive_status",
    "drive_verification_status",
    "drive_path",
    "metadata_drive_path",
    "local_removed",
}

RUN_INVENTORY_REQUIRED = {
    "entity",
    "project",
    "run_id",
}

ARTIFACT_INVENTORY_REQUIRED = {
    "entity",
    "project",
    "artifact_type",
    "collection",
    "version",
    "qualified_name",
    "digest",
    "size_bytes",
    "file_count",
}

ISSUE_COLUMNS = [
    "severity",
    "category",
    "entity",
    "project",
    "item_type",
    "item_id",
    "field",
    "expected",
    "actual",
    "message",
]


# ============================================================
# Generic utilities
# ============================================================


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config:
        raise ValueError("Configuration file is empty.")

    if not config.get("entity"):
        raise ValueError("Missing 'entity' in configuration.")

    if not config.get("projects"):
        raise ValueError("Missing 'projects' in configuration.")

    return config


def load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{name} not found: {path}")

    return pd.read_csv(
        path,
        dtype="object",
        keep_default_na=False,
    ).astype("object")


def require_columns(
    df: pd.DataFrame,
    required: set[str],
    name: str,
) -> None:
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{name} is missing required columns: "
            + ", ".join(sorted(missing))
        )


def parse_int(value: Any, default: int = 0) -> int:
    try:
        if value in (None, ""):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def is_true(value: Any) -> bool:
    return str(value).strip().lower() in {
        "true",
        "1",
        "yes",
        "y",
    }


def is_blank(value: Any) -> bool:
    return str(value).strip() in {"", "nan", "None", "<NA>"}


def bytes_to_human(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "0 B"

    size = float(num_bytes)

    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if abs(size) < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0

    return f"{size:.2f} EB"


def resolve_rclone(configured: str) -> str:
    candidate = Path(configured).expanduser()

    if candidate.exists():
        return str(candidate)

    resolved = shutil.which(configured)

    if resolved:
        return resolved

    raise RuntimeError(
        "rclone was not found. Configure "
        "transfer.rclone_executable in config/config.yaml."
    )


def remote_path(remote: str, root: str, *parts: str) -> str:
    components = []

    if root.strip("/"):
        components.append(root.strip("/"))

    for part in parts:
        part = str(part).strip("/")
        if part:
            components.append(part)

    return f"{remote}:{'/'.join(components)}"


def relative_to_drive_root(
    full_remote_path: str,
    drive_remote: str,
    drive_root: str,
) -> str | None:
    base = f"{drive_remote}:{drive_root.strip('/')}"
    value = str(full_remote_path).strip()

    if value == base:
        return ""

    prefix = base + "/"

    if value.startswith(prefix):
        return value[len(prefix):].strip("/")

    return None


def make_issue(
    severity: str,
    category: str,
    item_type: str,
    item_id: str,
    message: str,
    *,
    entity: str = "",
    project: str = "",
    field: str = "",
    expected: Any = "",
    actual: Any = "",
) -> dict:
    return {
        "severity": severity,
        "category": category,
        "entity": entity,
        "project": project,
        "item_type": item_type,
        "item_id": item_id,
        "field": field,
        "expected": expected,
        "actual": actual,
        "message": message,
    }


def add_issue(issues: list[dict], **kwargs: Any) -> None:
    issues.append(make_issue(**kwargs))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)


# ============================================================
# Duplicate / key helpers
# ============================================================


def run_key_from_row(row: pd.Series) -> tuple[str, str, str]:
    return (
        str(row["entity"]),
        str(row["project"]),
        str(row["run_id"]),
    )


def run_key_to_text(key: tuple[str, str, str]) -> str:
    return "/".join(key)


def duplicate_rows(
    df: pd.DataFrame,
    subset: list[str],
) -> pd.DataFrame:
    return df[df.duplicated(subset=subset, keep=False)].copy()


# ============================================================
# Local run audit
# ============================================================


def audit_runs_local(
    runs_inventory: pd.DataFrame,
    runs_manifest: pd.DataFrame,
    projects: list[str],
    issues: list[dict],
) -> dict:
    inventory = runs_inventory[
        runs_inventory["project"].isin(projects)
    ].copy()

    manifest = runs_manifest[
        runs_manifest["project"].isin(projects)
    ].copy()

    inventory_duplicates = duplicate_rows(inventory, RUN_KEY)
    manifest_duplicates = duplicate_rows(manifest, RUN_KEY)

    for _, row in inventory_duplicates.iterrows():
        key = run_key_from_row(row)
        add_issue(
            issues,
            severity="ERROR",
            category="run_inventory_duplicate",
            entity=key[0],
            project=key[1],
            item_type="run",
            item_id=key[2],
            message="Duplicate run key in reports/runs.csv.",
        )

    for _, row in manifest_duplicates.iterrows():
        key = run_key_from_row(row)
        add_issue(
            issues,
            severity="ERROR",
            category="run_manifest_duplicate",
            entity=key[0],
            project=key[1],
            item_type="run",
            item_id=key[2],
            message="Duplicate run key in runs backup manifest.",
        )

    inventory_keys = {
        run_key_from_row(row)
        for _, row in inventory.iterrows()
    }

    manifest_keys = {
        run_key_from_row(row)
        for _, row in manifest.iterrows()
    }

    missing = inventory_keys - manifest_keys
    extra = manifest_keys - inventory_keys

    for key in sorted(missing):
        add_issue(
            issues,
            severity="ERROR",
            category="run_missing_manifest",
            entity=key[0],
            project=key[1],
            item_type="run",
            item_id=key[2],
            message="Run exists in inventory but not in backup manifest.",
        )

    for key in sorted(extra):
        add_issue(
            issues,
            severity="WARNING",
            category="run_extra_manifest",
            entity=key[0],
            project=key[1],
            item_type="run",
            item_id=key[2],
            message="Run exists in backup manifest but not in inventory.",
        )

    status_checks = {
        "status": "OK",
        "metadata_status": "OK",
        "config_status": "OK",
        "summary_status": "OK",
        "history_status": "OK",
        "drive_status": "VERIFIED",
        "verification_status": "OK",
    }

    verified = 0

    for _, row in manifest.iterrows():
        key = run_key_from_row(row)
        row_ok = True

        for field, expected in status_checks.items():
            actual = str(row.get(field, ""))

            if actual != expected:
                row_ok = False
                add_issue(
                    issues,
                    severity="ERROR",
                    category="run_status",
                    entity=key[0],
                    project=key[1],
                    item_type="run",
                    item_id=key[2],
                    field=field,
                    expected=expected,
                    actual=actual,
                    message=f"Unexpected run manifest status: {field}.",
                )

        if not is_true(row.get("local_removed", "")):
            add_issue(
                issues,
                severity="WARNING",
                category="run_local_cleanup",
                entity=key[0],
                project=key[1],
                item_type="run",
                item_id=key[2],
                field="local_removed",
                expected=True,
                actual=row.get("local_removed", ""),
                message=(
                    "Run is verified on Drive but its local_removed flag "
                    "is not true. This does not imply remote data loss."
                ),
            )

        if not is_blank(row.get("error", "")):
            row_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="run_error_field",
                entity=key[0],
                project=key[1],
                item_type="run",
                item_id=key[2],
                field="error",
                actual=row.get("error", ""),
                message="Run manifest contains a backup error.",
            )

        if not is_blank(row.get("transfer_error", "")):
            row_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="run_transfer_error_field",
                entity=key[0],
                project=key[1],
                item_type="run",
                item_id=key[2],
                field="transfer_error",
                actual=row.get("transfer_error", ""),
                message="Run manifest contains a transfer error.",
            )

        if row_ok:
            verified += 1

    return {
        "expected": len(inventory),
        "manifest_entries": len(manifest),
        "verified_local_manifest": verified,
        "missing_manifest": len(missing),
        "extra_manifest": len(extra),
        "inventory_duplicate_rows": len(inventory_duplicates),
        "manifest_duplicate_rows": len(manifest_duplicates),
    }


# ============================================================
# Local artifact audit
# ============================================================


def audit_artifacts_local(
    artifacts_inventory: pd.DataFrame,
    artifacts_manifest: pd.DataFrame,
    projects: list[str],
    issues: list[dict],
) -> dict:
    inventory = artifacts_inventory[
        artifacts_inventory["project"].isin(projects)
    ].copy()

    manifest = artifacts_manifest[
        artifacts_manifest["project"].isin(projects)
    ].copy()

    inventory_duplicates = duplicate_rows(inventory, ARTIFACT_KEY)
    manifest_duplicates = duplicate_rows(manifest, ARTIFACT_KEY)

    for _, row in inventory_duplicates.iterrows():
        add_issue(
            issues,
            severity="ERROR",
            category="artifact_inventory_duplicate",
            entity=str(row.get("entity", "")),
            project=str(row.get("project", "")),
            item_type="artifact",
            item_id=str(row["qualified_name"]),
            message="Duplicate artifact qualified_name in reports/artifacts.csv.",
        )

    for _, row in manifest_duplicates.iterrows():
        add_issue(
            issues,
            severity="ERROR",
            category="artifact_manifest_duplicate",
            entity=str(row.get("entity", "")),
            project=str(row.get("project", "")),
            item_type="artifact",
            item_id=str(row["qualified_name"]),
            message="Duplicate artifact qualified_name in transfer manifest.",
        )

    inventory_names = set(inventory["qualified_name"].astype(str))
    manifest_names = set(manifest["qualified_name"].astype(str))

    missing = inventory_names - manifest_names
    extra = manifest_names - inventory_names

    inventory_lookup = (
        inventory.drop_duplicates("qualified_name")
        .set_index("qualified_name", drop=False)
    )

    manifest_lookup = (
        manifest.drop_duplicates("qualified_name")
        .set_index("qualified_name", drop=False)
    )

    for name in sorted(missing):
        row = inventory_lookup.loc[name]
        add_issue(
            issues,
            severity="ERROR",
            category="artifact_missing_manifest",
            entity=str(row.get("entity", "")),
            project=str(row.get("project", "")),
            item_type="artifact",
            item_id=name,
            message="Artifact exists in inventory but not in transfer manifest.",
        )

    for name in sorted(extra):
        row = manifest_lookup.loc[name]
        add_issue(
            issues,
            severity="WARNING",
            category="artifact_extra_manifest",
            entity=str(row.get("entity", "")),
            project=str(row.get("project", "")),
            item_type="artifact",
            item_id=name,
            message="Artifact exists in transfer manifest but not in inventory.",
        )

    status_checks = {
        "download_status": "OK",
        "local_verification_status": "OK",
        "drive_status": "VERIFIED",
        "drive_verification_status": "OK",
    }

    verified = 0

    for name in sorted(inventory_names & manifest_names):
        inv = inventory_lookup.loc[name]
        man = manifest_lookup.loc[name]

        entity = str(inv.get("entity", ""))
        project = str(inv.get("project", ""))
        row_ok = True

        for field, expected in status_checks.items():
            actual = str(man.get(field, ""))

            if actual != expected:
                row_ok = False
                add_issue(
                    issues,
                    severity="ERROR",
                    category="artifact_status",
                    entity=entity,
                    project=project,
                    item_type="artifact",
                    item_id=name,
                    field=field,
                    expected=expected,
                    actual=actual,
                    message=f"Unexpected artifact manifest status: {field}.",
                )

        if not is_true(man.get("local_removed", "")):
            add_issue(
                issues,
                severity="WARNING",
                category="artifact_local_cleanup",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="local_removed",
                expected=True,
                actual=man.get("local_removed", ""),
                message=(
                    "Artifact is verified on Drive but its local_removed flag "
                    "is not true. This does not imply remote data loss."
                ),
            )

        digest_expected = str(inv.get("digest", "")).strip()
        digest_actual = str(man.get("digest", "")).strip()

        if digest_expected != digest_actual:
            row_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="artifact_digest",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="digest",
                expected=digest_expected,
                actual=digest_actual,
                message="Artifact digest differs between inventory and manifest.",
            )

        inv_size = parse_int(inv.get("size_bytes", 0))
        man_inv_size = parse_int(man.get("inventory_size_bytes", 0))

        if inv_size != man_inv_size:
            row_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="artifact_inventory_size",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="inventory_size_bytes",
                expected=inv_size,
                actual=man_inv_size,
                message="Artifact inventory size differs from manifest copy.",
            )

        inv_files = parse_int(inv.get("file_count", 0))
        man_inv_files = parse_int(man.get("inventory_file_count", 0))

        if inv_files != man_inv_files:
            row_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="artifact_inventory_file_count",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="inventory_file_count",
                expected=inv_files,
                actual=man_inv_files,
                message="Artifact inventory file count differs from manifest copy.",
            )

        if not is_blank(man.get("error", "")):
            row_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="artifact_error_field",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="error",
                actual=man.get("error", ""),
                message="Artifact manifest contains an error.",
            )

        if row_ok:
            verified += 1

    return {
        "expected": len(inventory),
        "manifest_entries": len(manifest),
        "verified_local_manifest": verified,
        "missing_manifest": len(missing),
        "extra_manifest": len(extra),
        "inventory_duplicate_rows": len(inventory_duplicates),
        "manifest_duplicate_rows": len(manifest_duplicates),
    }


# ============================================================
# rclone remote listing
# ============================================================


def stream_rclone_ls(
    rclone: str,
    remote: str,
) -> Iterable[tuple[int, str]]:
    """
    Stream `rclone ls` output as (size_bytes, relative_path).

    `rclone ls` recursively lists objects and prints size + path.
    Streaming avoids loading a potentially large Drive listing into memory.
    """

    command = [
        rclone,
        "ls",
        remote,
        "--fast-list",
    ]

    print(f"\nRemote listing: {remote}")

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if process.stdout is None:
        raise RuntimeError("Could not read rclone stdout.")

    pattern = re.compile(r"^\s*(\d+)\s+(.*)$")

    for raw_line in process.stdout:
        line = raw_line.rstrip("\r\n")

        if not line:
            continue

        match = pattern.match(line)

        if not match:
            continue

        yield int(match.group(1)), match.group(2).replace("\\", "/")

    stderr = ""

    if process.stderr is not None:
        stderr = process.stderr.read()

    return_code = process.wait()

    if return_code != 0:
        raise RuntimeError(
            f"rclone ls failed for {remote} with exit code "
            f"{return_code}: {stderr.strip()}"
        )


# ============================================================
# Remote artifact audit
# ============================================================


def audit_artifacts_remote(
    artifacts_manifest: pd.DataFrame,
    projects: list[str],
    rclone: str,
    drive_remote: str,
    drive_root: str,
    issues: list[dict],
) -> dict:
    manifest = artifacts_manifest[
        artifacts_manifest["project"].isin(projects)
    ].copy()

    payload_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"files": 0, "bytes": 0}
    )

    metadata_files: dict[str, int] = {}

    artifact_remote = remote_path(
        drive_remote,
        drive_root,
        "artifacts",
    )

    artifact_file_counter = 0

    for size, path in stream_rclone_ls(rclone, artifact_remote):
        artifact_file_counter += 1

        if artifact_file_counter % 25000 == 0:
            print(
                f"  Listed {artifact_file_counter:,} "
                "artifact payload files..."
            )

        parts = PurePosixPath(path).parts

        # Under artifacts/ the path is:
        # entity/project/type/collection/version/<artifact-file...>
        if len(parts) < 6:
            add_issue(
                issues,
                severity="WARNING",
                category="remote_artifact_unexpected_path",
                item_type="remote_file",
                item_id=f"artifacts/{path}",
                message=(
                    "Unexpected file path under the remote artifacts root; "
                    "it could not be associated with an artifact version."
                ),
            )
            continue

        artifact_dir = (
            "artifacts/"
            + PurePosixPath(*parts[:5]).as_posix()
        )

        payload_stats[artifact_dir]["files"] += 1
        payload_stats[artifact_dir]["bytes"] += size

    metadata_remote = remote_path(
        drive_remote,
        drive_root,
        "artifact_metadata",
    )

    metadata_counter = 0

    for size, path in stream_rclone_ls(rclone, metadata_remote):
        metadata_counter += 1

        if metadata_counter % 25000 == 0:
            print(
                f"  Listed {metadata_counter:,} "
                "artifact metadata files..."
            )

        metadata_files[
            "artifact_metadata/" + path.strip("/")
        ] = size

    expected_payload_dirs: set[str] = set()
    expected_metadata_files: set[str] = set()
    remote_verified = 0

    for _, row in manifest.iterrows():
        name = str(row["qualified_name"])
        entity = str(row.get("entity", ""))
        project = str(row.get("project", ""))

        payload_rel = relative_to_drive_root(
            str(row.get("drive_path", "")),
            drive_remote,
            drive_root,
        )

        metadata_rel = relative_to_drive_root(
            str(row.get("metadata_drive_path", "")),
            drive_remote,
            drive_root,
        )

        if payload_rel is None:
            add_issue(
                issues,
                severity="ERROR",
                category="artifact_drive_path",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="drive_path",
                actual=row.get("drive_path", ""),
                message=(
                    "Artifact drive_path does not belong to the configured "
                    "Drive remote/root."
                ),
            )
            continue

        if metadata_rel is None:
            add_issue(
                issues,
                severity="ERROR",
                category="artifact_metadata_drive_path",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="metadata_drive_path",
                actual=row.get("metadata_drive_path", ""),
                message=(
                    "Artifact metadata_drive_path does not belong to the "
                    "configured Drive remote/root."
                ),
            )
            continue

        expected_payload_dirs.add(payload_rel)
        expected_metadata_files.add(metadata_rel)

        expected_files = parse_int(
            row.get("local_file_count", 0)
        )

        expected_bytes = parse_int(
            row.get("local_payload_bytes", 0)
        )

        remote = payload_stats.get(
            payload_rel,
            {"files": 0, "bytes": 0},
        )

        item_ok = True

        if remote["files"] != expected_files:
            item_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="remote_artifact_file_count",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="local_file_count",
                expected=expected_files,
                actual=remote["files"],
                message=(
                    "Remote artifact payload file count differs from the "
                    "verified local payload recorded during transfer."
                ),
            )

        if remote["bytes"] != expected_bytes:
            item_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="remote_artifact_bytes",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="local_payload_bytes",
                expected=expected_bytes,
                actual=remote["bytes"],
                message=(
                    "Remote artifact payload byte count differs from the "
                    "verified local payload recorded during transfer."
                ),
            )

        if metadata_rel not in metadata_files:
            item_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="remote_artifact_metadata_missing",
                entity=entity,
                project=project,
                item_type="artifact",
                item_id=name,
                field="metadata_drive_path",
                expected=metadata_rel,
                actual="MISSING",
                message="Artifact metadata JSON is missing on Google Drive.",
            )

        if item_ok:
            remote_verified += 1

    extra_payload_dirs = set(payload_stats) - expected_payload_dirs
    extra_metadata = set(metadata_files) - expected_metadata_files

    for value in sorted(extra_payload_dirs):
        add_issue(
            issues,
            severity="WARNING",
            category="remote_artifact_extra_payload",
            item_type="remote_artifact_directory",
            item_id=value,
            message=(
                "Google Drive contains an artifact payload directory that "
                "is not present in the selected transfer manifest."
            ),
        )

    for value in sorted(extra_metadata):
        add_issue(
            issues,
            severity="WARNING",
            category="remote_artifact_extra_metadata",
            item_type="remote_metadata_file",
            item_id=value,
            message=(
                "Google Drive contains an artifact metadata file that is "
                "not present in the selected transfer manifest."
            ),
        )

    return {
        "manifest_entries": len(manifest),
        "remote_verified": remote_verified,
        "remote_payload_files": artifact_file_counter,
        "remote_payload_bytes": sum(
            value["bytes"] for value in payload_stats.values()
        ),
        "remote_metadata_files": metadata_counter,
        "extra_payload_directories": len(extra_payload_dirs),
        "extra_metadata_files": len(extra_metadata),
    }


# ============================================================
# Remote run audit
# ============================================================


def expected_run_file_count(row: pd.Series) -> int:
    count = 0

    for field in [
        "metadata_status",
        "config_status",
        "summary_status",
    ]:
        if str(row.get(field, "")) == "OK":
            count += 1

    if str(row.get("history_status", "")) == "OK":
        count += parse_int(
            row.get("history_files", 0)
        )

    return count


def audit_runs_remote(
    runs_manifest: pd.DataFrame,
    projects: list[str],
    rclone: str,
    drive_remote: str,
    drive_root: str,
    issues: list[dict],
) -> dict:
    manifest = runs_manifest[
        runs_manifest["project"].isin(projects)
    ].copy()

    run_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"files": 0, "bytes": 0}
    )

    unexpected_files: list[str] = []

    projects_remote = remote_path(
        drive_remote,
        drive_root,
        "projects",
    )

    remote_file_counter = 0

    for size, path in stream_rclone_ls(rclone, projects_remote):
        remote_file_counter += 1

        if remote_file_counter % 25000 == 0:
            print(
                f"  Listed {remote_file_counter:,} run backup files..."
            )

        parts = PurePosixPath(path).parts

        # Under projects/ the path is:
        # project/runs/run_id/<backup-file...>
        if len(parts) < 4 or parts[1] != "runs":
            unexpected_files.append(
                "projects/" + path.strip("/")
            )
            continue

        run_dir = (
            "projects/"
            + PurePosixPath(*parts[:3]).as_posix()
        )

        run_stats[run_dir]["files"] += 1
        run_stats[run_dir]["bytes"] += size

    expected_run_dirs: set[str] = set()
    remote_verified = 0

    for _, row in manifest.iterrows():
        key = run_key_from_row(row)
        key_text = run_key_to_text(key)

        drive_rel = relative_to_drive_root(
            str(row.get("drive_path", "")),
            drive_remote,
            drive_root,
        )

        if drive_rel is None:
            add_issue(
                issues,
                severity="ERROR",
                category="run_drive_path",
                entity=key[0],
                project=key[1],
                item_type="run",
                item_id=key[2],
                field="drive_path",
                actual=row.get("drive_path", ""),
                message=(
                    "Run drive_path does not belong to the configured "
                    "Drive remote/root."
                ),
            )
            continue

        expected_run_dirs.add(drive_rel)

        expected_files = expected_run_file_count(row)
        expected_bytes = parse_int(
            row.get("backup_bytes", 0)
        )

        remote = run_stats.get(
            drive_rel,
            {"files": 0, "bytes": 0},
        )

        item_ok = True

        if remote["files"] != expected_files:
            item_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="remote_run_file_count",
                entity=key[0],
                project=key[1],
                item_type="run",
                item_id=key[2],
                field="file_count",
                expected=expected_files,
                actual=remote["files"],
                message=(
                    "Remote run backup file count differs from the "
                    "manifest-derived expected count."
                ),
            )

        if remote["bytes"] != expected_bytes:
            item_ok = False
            add_issue(
                issues,
                severity="ERROR",
                category="remote_run_bytes",
                entity=key[0],
                project=key[1],
                item_type="run",
                item_id=key[2],
                field="backup_bytes",
                expected=expected_bytes,
                actual=remote["bytes"],
                message=(
                    "Remote run backup byte count differs from backup_bytes "
                    "recorded before the local copy was removed."
                ),
            )

        if item_ok:
            remote_verified += 1

    extra_run_dirs = set(run_stats) - expected_run_dirs

    for value in sorted(extra_run_dirs):
        add_issue(
            issues,
            severity="WARNING",
            category="remote_run_extra_directory",
            item_type="remote_run_directory",
            item_id=value,
            message=(
                "Google Drive contains a run directory that is not present "
                "in the selected run manifest."
            ),
        )

    for value in unexpected_files:
        add_issue(
            issues,
            severity="WARNING",
            category="remote_projects_unexpected_file",
            item_type="remote_file",
            item_id=value,
            message=(
                "Unexpected file found under WandB_Backup/projects that "
                "does not match project/runs/run_id/... structure."
            ),
        )

    return {
        "manifest_entries": len(manifest),
        "remote_verified": remote_verified,
        "remote_files": remote_file_counter,
        "remote_bytes": sum(
            value["bytes"] for value in run_stats.values()
        ),
        "extra_run_directories": len(extra_run_dirs),
        "unexpected_files": len(unexpected_files),
    }


# ============================================================
# Remote control-file audit
# ============================================================


def remote_stat(
    rclone: str,
    remote_file: str,
) -> dict | None:
    command = [
        rclone,
        "lsjson",
        remote_file,
        "--stat",
        "--no-modtime",
        "--no-mimetype",
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )

    if result.returncode != 0:
        return None

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError:
        return None


def audit_control_files(
    rclone: str,
    drive_remote: str,
    drive_root: str,
    local_files: list[tuple[str, Path, tuple[str, ...]]],
    issues: list[dict],
) -> dict:
    verified = 0

    for label, local_path, remote_parts in local_files:
        remote_file = remote_path(
            drive_remote,
            drive_root,
            *remote_parts,
        )

        stat = remote_stat(
            rclone,
            remote_file,
        )

        if stat is None:
            add_issue(
                issues,
                severity="ERROR",
                category="remote_control_file_missing",
                item_type="control_file",
                item_id=label,
                expected=remote_file,
                actual="MISSING/UNREADABLE",
                message="Required backup control file is missing on Drive.",
            )
            continue

        if not local_path.exists():
            add_issue(
                issues,
                severity="ERROR",
                category="local_control_file_missing",
                item_type="control_file",
                item_id=label,
                expected=str(local_path),
                actual="MISSING",
                message="Required local control file is missing.",
            )
            continue

        local_size = local_path.stat().st_size
        remote_size = parse_int(stat.get("Size", -1), -1)

        if local_size != remote_size:
            add_issue(
                issues,
                severity="ERROR",
                category="remote_control_file_size",
                item_type="control_file",
                item_id=label,
                field="size_bytes",
                expected=local_size,
                actual=remote_size,
                message=(
                    "Remote control file size differs from the current "
                    "local copy."
                ),
            )
            continue

        verified += 1

    return {
        "expected": len(local_files),
        "remote_verified": verified,
    }


# ============================================================
# Per-project report
# ============================================================


def build_project_report(
    projects: list[str],
    runs_inventory: pd.DataFrame,
    runs_manifest: pd.DataFrame,
    artifacts_inventory: pd.DataFrame,
    artifacts_manifest: pd.DataFrame,
    remote_run_ok: dict[str, bool] | None = None,
    remote_artifact_ok: dict[str, bool] | None = None,
) -> pd.DataFrame:
    rows = []

    for project in projects:
        run_inv = runs_inventory[
            runs_inventory["project"] == project
        ]
        run_man = runs_manifest[
            runs_manifest["project"] == project
        ]
        art_inv = artifacts_inventory[
            artifacts_inventory["project"] == project
        ]
        art_man = artifacts_manifest[
            artifacts_manifest["project"] == project
        ]

        run_verified = int(
            (
                (run_man["status"] == "OK")
                & (run_man["drive_status"] == "VERIFIED")
                & (run_man["verification_status"] == "OK")
            ).sum()
        )

        art_verified = int(
            (
                (art_man["download_status"] == "OK")
                & (art_man["local_verification_status"] == "OK")
                & (art_man["drive_status"] == "VERIFIED")
                & (art_man["drive_verification_status"] == "OK")
            ).sum()
        )

        rows.append(
            {
                "project": project,
                "expected_runs": len(run_inv),
                "run_manifest_entries": len(run_man),
                "run_manifest_verified": run_verified,
                "expected_artifacts": len(art_inv),
                "artifact_manifest_entries": len(art_man),
                "artifact_manifest_verified": art_verified,
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# Terminal output
# ============================================================


def print_summary(
    run_summary: dict,
    artifact_summary: dict,
    remote_run_summary: dict | None,
    remote_artifact_summary: dict | None,
    control_summary: dict | None,
    issues: list[dict],
    remote_audit: bool,
) -> None:
    errors = sum(
        1 for issue in issues if issue["severity"] == "ERROR"
    )
    warnings = sum(
        1 for issue in issues if issue["severity"] == "WARNING"
    )

    print("\n")
    print("=" * 72)
    print("W&B ARCHIVE FINAL VERIFICATION")
    print("=" * 72)

    print("\nRUNS")
    print(f"  Expected from inventory:       {run_summary['expected']:,}")
    print(f"  Manifest entries:              {run_summary['manifest_entries']:,}")
    print(
        f"  Manifest fully verified:       "
        f"{run_summary['verified_local_manifest']:,}"
    )

    if remote_run_summary is not None:
        print(
            f"  Independently found on Drive:  "
            f"{remote_run_summary['remote_verified']:,}"
        )
        print(
            f"  Remote run backup volume:      "
            f"{bytes_to_human(remote_run_summary['remote_bytes'])}"
        )

    print("\nARTIFACTS")
    print(f"  Expected from inventory:       {artifact_summary['expected']:,}")
    print(f"  Manifest entries:              {artifact_summary['manifest_entries']:,}")
    print(
        f"  Manifest fully verified:       "
        f"{artifact_summary['verified_local_manifest']:,}"
    )

    if remote_artifact_summary is not None:
        print(
            f"  Independently found on Drive:  "
            f"{remote_artifact_summary['remote_verified']:,}"
        )
        print(
            f"  Remote artifact payload:       "
            f"{bytes_to_human(remote_artifact_summary['remote_payload_bytes'])}"
        )
        print(
            f"  Remote artifact metadata:      "
            f"{remote_artifact_summary['remote_metadata_files']:,} files"
        )

    if control_summary is not None:
        print("\nCONTROL FILES")
        print(
            f"  Verified on Drive:             "
            f"{control_summary['remote_verified']:,}/"
            f"{control_summary['expected']:,}"
        )

    print("\nISSUES")
    print(f"  Errors:                        {errors:,}")
    print(f"  Warnings:                      {warnings:,}")

    print("\n" + "=" * 72)

    if errors == 0 and remote_audit:
        print("FINAL STATUS: SAFE FOR W&B CLEANUP")
    elif errors == 0 and not remote_audit:
        print("FINAL STATUS: LOCALLY CONSISTENT — REMOTE AUDIT SKIPPED")
    else:
        print("FINAL STATUS: NOT SAFE FOR W&B CLEANUP")

    print("=" * 72)


# ============================================================
# Main
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Perform a final independent audit of the W&B backup by "
            "cross-checking inventories, manifests, and Google Drive."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
    )

    parser.add_argument(
        "--runs-inventory",
        type=Path,
        default=Path("reports/runs.csv"),
    )

    parser.add_argument(
        "--artifacts-inventory",
        type=Path,
        default=Path("reports/artifacts.csv"),
    )

    parser.add_argument(
        "--runs-manifest",
        type=Path,
        default=Path(
            "wandb_archive/manifests/runs_backup_manifest.csv"
        ),
    )

    parser.add_argument(
        "--artifacts-manifest",
        type=Path,
        default=Path(
            "wandb_archive/manifests/artifacts_transfer_manifest.csv"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
    )

    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help=(
            "Audit only one configured project. By default all configured "
            "projects are audited."
        ),
    )

    parser.add_argument(
        "--skip-remote",
        action="store_true",
        help=(
            "Skip the independent Google Drive listing. Useful for a quick "
            "local consistency check, but it will NOT produce SAFE FOR "
            "W&B CLEANUP status."
        ),
    )

    args = parser.parse_args()

    config = load_config(args.config)
    projects = list(config["projects"])

    if args.project:
        if args.project not in projects:
            raise ValueError(
                f"Project '{args.project}' is not listed in config/config.yaml."
            )
        projects = [args.project]

    runs_inventory = load_csv(
        args.runs_inventory,
        "Runs inventory",
    )
    artifacts_inventory = load_csv(
        args.artifacts_inventory,
        "Artifacts inventory",
    )
    runs_manifest = load_csv(
        args.runs_manifest,
        "Runs backup manifest",
    )
    artifacts_manifest = load_csv(
        args.artifacts_manifest,
        "Artifacts transfer manifest",
    )

    require_columns(
        runs_inventory,
        RUN_INVENTORY_REQUIRED,
        "reports/runs.csv",
    )
    require_columns(
        artifacts_inventory,
        ARTIFACT_INVENTORY_REQUIRED,
        "reports/artifacts.csv",
    )
    require_columns(
        runs_manifest,
        RUN_MANIFEST_REQUIRED,
        "runs_backup_manifest.csv",
    )
    require_columns(
        artifacts_manifest,
        ARTIFACT_MANIFEST_REQUIRED,
        "artifacts_transfer_manifest.csv",
    )

    print("=" * 72)
    print("W&B PROJECT ARCHIVER — FINAL ARCHIVE VERIFICATION")
    print("=" * 72)
    print(f"Projects: {len(projects)}")
    print(f"Runs in inventory: {len(runs_inventory[runs_inventory['project'].isin(projects)]):,}")
    print(
        "Artifacts in inventory: "
        f"{len(artifacts_inventory[artifacts_inventory['project'].isin(projects)]):,}"
    )
    print(f"Independent Drive audit: {not args.skip_remote}")
    print("No W&B or Google Drive data will be modified.")

    issues: list[dict] = []

    # --------------------------------------------------------
    # Local inventory <-> manifest consistency
    # --------------------------------------------------------

    print("\nChecking run inventory against run manifest...")
    run_summary = audit_runs_local(
        runs_inventory,
        runs_manifest,
        projects,
        issues,
    )

    print("Checking artifact inventory against artifact manifest...")
    artifact_summary = audit_artifacts_local(
        artifacts_inventory,
        artifacts_manifest,
        projects,
        issues,
    )

    remote_run_summary = None
    remote_artifact_summary = None
    control_summary = None

    # --------------------------------------------------------
    # Independent Google Drive audit
    # --------------------------------------------------------

    if not args.skip_remote:
        transfer_config = config.get("transfer", {})

        rclone = resolve_rclone(
            str(
                transfer_config.get(
                    "rclone_executable",
                    "rclone",
                )
            )
        )

        drive_remote = str(
            transfer_config.get(
                "drive_remote",
                "gdrive",
            )
        )

        drive_root = str(
            transfer_config.get(
                "drive_path",
                "WandB_Backup",
            )
        )

        print("\nStarting independent Google Drive audit.")
        print(
            "This recursively lists the backup on Drive without "
            "downloading payload files."
        )

        remote_run_summary = audit_runs_remote(
            runs_manifest,
            projects,
            rclone,
            drive_remote,
            drive_root,
            issues,
        )

        remote_artifact_summary = audit_artifacts_remote(
            artifacts_manifest,
            projects,
            rclone,
            drive_remote,
            drive_root,
            issues,
        )

        # Only audit global control files when the full configured
        # project set is being checked. A project-scoped audit would
        # compare a subset against global manifests and be misleading.
        if set(projects) == set(config["projects"]):
            control_summary = audit_control_files(
                rclone,
                drive_remote,
                drive_root,
                [
                    (
                        "runs_backup_manifest.csv",
                        args.runs_manifest,
                        (
                            "manifests",
                            "runs_backup_manifest.csv",
                        ),
                    ),
                    (
                        "artifacts_transfer_manifest.csv",
                        args.artifacts_manifest,
                        (
                            "manifests",
                            "artifacts_transfer_manifest.csv",
                        ),
                    ),
                    (
                        "artifacts.csv",
                        args.artifacts_inventory,
                        (
                            "inventory",
                            "artifacts.csv",
                        ),
                    ),
                ],
                issues,
            )

    # --------------------------------------------------------
    # Reports
    # --------------------------------------------------------

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    issues_df = pd.DataFrame(
        issues,
        columns=ISSUE_COLUMNS,
    )

    issues_path = (
        args.output_dir
        / "archive_verification_issues.csv"
    )

    issues_df.to_csv(
        issues_path,
        index=False,
    )

    project_report = build_project_report(
        projects,
        runs_inventory,
        runs_manifest,
        artifacts_inventory,
        artifacts_manifest,
    )

    project_report_path = (
        args.output_dir
        / "archive_verification_by_project.csv"
    )

    project_report.to_csv(
        project_report_path,
        index=False,
    )

    errors = sum(
        1 for issue in issues if issue["severity"] == "ERROR"
    )
    warnings = sum(
        1 for issue in issues if issue["severity"] == "WARNING"
    )

    remote_audit = not args.skip_remote

    final_status = (
        "SAFE_FOR_WANDB_CLEANUP"
        if errors == 0 and remote_audit
        else (
            "LOCALLY_CONSISTENT_REMOTE_AUDIT_SKIPPED"
            if errors == 0
            else "NOT_SAFE_FOR_WANDB_CLEANUP"
        )
    )

    summary = {
        "generated_at_utc": utc_now(),
        "projects": projects,
        "remote_audit_performed": remote_audit,
        "final_status": final_status,
        "runs": {
            **run_summary,
            "remote": remote_run_summary,
        },
        "artifacts": {
            **artifact_summary,
            "remote": remote_artifact_summary,
        },
        "control_files": control_summary,
        "issues": {
            "errors": errors,
            "warnings": warnings,
            "total": len(issues),
        },
        "notes": [
            (
                "Artifact digest validation is inventory-to-manifest. "
                "The independent Drive audit validates remote payload "
                "file counts and byte totals against the payload that was "
                "locally verified before transfer."
            ),
            (
                "The transfer pipeline already used rclone check before "
                "deleting local staging data; this script provides a second "
                "independent post-transfer listing audit."
            ),
        ],
    }

    summary_path = (
        args.output_dir
        / "archive_verification_summary.json"
    )

    save_json(
        summary_path,
        summary,
    )

    print_summary(
        run_summary,
        artifact_summary,
        remote_run_summary,
        remote_artifact_summary,
        control_summary,
        issues,
        remote_audit,
    )

    print("\nReports saved to:")
    print(f"  {summary_path}")
    print(f"  {issues_path}")
    print(f"  {project_report_path}")

    if errors > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()

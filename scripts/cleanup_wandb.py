from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import wandb
import yaml
from tqdm import tqdm


CLEANUP_MANIFEST_COLUMNS = [
    "entity", "project", "artifact_type", "collection", "version",
    "qualified_name", "digest", "inventory_size_bytes", "inventory_file_count",
    "is_link", "source_qualified_name", "drive_status",
    "drive_verification_status", "drive_path", "metadata_drive_path",
    "archive_transferred_at", "archive_local_removed", "aliases_before_delete",
    "delete_aliases", "cleanup_status", "attempts", "error", "deleted_at",
    "updated_at",
]

DEFAULT_SYSTEM_MANAGED_ARTIFACT_TYPES = {"wandb-history", "wandb-events"}
COMPLETED_CLEANUP_STATUSES = {"DELETED", "ALREADY_ABSENT", "SKIPPED_SYSTEM_MANAGED"}
SAFE_ARCHIVE_STATUS = "SAFE_FOR_WANDB_CLEANUP"
EXECUTION_CONFIRMATION = "DELETE_VERIFIED_ARTIFACTS"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def bytes_to_human(num_bytes: int | float | None) -> str:
    if num_bytes is None:
        return "0 B"
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if abs(size) < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} EB"


def parse_int(value: Any, default: int = 0) -> int:
    try:
        if value in ("", None):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def load_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not config:
        raise ValueError("Configuration file is empty.")
    return config


def validate_final_archive_audit(summary_path: Path) -> dict:
    if not summary_path.exists():
        raise RuntimeError(
            "Final archive verification summary was not found:\n"
            f"  {summary_path}\n\n"
            "Run scripts/verify_archive.py successfully before cleanup."
        )
    with summary_path.open("r", encoding="utf-8") as file:
        summary = json.load(file)
    final_status = summary.get("final_status")
    remote_audit = bool(summary.get("remote_audit_performed"))
    if final_status != SAFE_ARCHIVE_STATUS:
        raise RuntimeError(
            "Archive cleanup safety gate failed.\n"
            f"Expected final_status={SAFE_ARCHIVE_STATUS!r}, found {final_status!r}."
        )
    if not remote_audit:
        raise RuntimeError(
            "Archive cleanup safety gate failed: the final verification did not "
            "include the independent Google Drive audit."
        )
    return summary


def load_artifact_manifest(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Artifact transfer manifest not found: {path}")
    df = pd.read_csv(path, dtype="object", keep_default_na=False)
    required = {
        "entity", "project", "artifact_type", "collection", "version",
        "qualified_name", "digest", "inventory_size_bytes", "inventory_file_count",
        "is_link", "source_qualified_name", "drive_status",
        "drive_verification_status", "drive_path", "metadata_drive_path",
        "transferred_at", "local_removed",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            "Artifact transfer manifest is missing required columns: "
            + ", ".join(sorted(missing))
        )
    duplicated = df["qualified_name"].duplicated(keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, "qualified_name"].astype(str).head(10).tolist()
        raise RuntimeError(
            "Artifact transfer manifest contains duplicate qualified_name entries. "
            "Cleanup is blocked.\nExamples:\n  " + "\n  ".join(examples)
        )
    return df.astype("object")


def eligible_artifacts(
    manifest: pd.DataFrame,
    projects: list[str],
    project_filter: str | None,
    artifact_type_filter: str | None,
    collection_filter: str | None,
) -> pd.DataFrame:
    selected = manifest[
        (manifest["drive_status"] == "VERIFIED")
        & (manifest["drive_verification_status"] == "OK")
    ].copy()
    selected = selected[selected["project"].isin(projects)]
    if project_filter:
        selected = selected[selected["project"] == project_filter]
    if artifact_type_filter:
        selected = selected[selected["artifact_type"] == artifact_type_filter]
    if collection_filter:
        selected = selected[selected["collection"] == collection_filter]
    return selected


def load_cleanup_manifest(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype="object", keep_default_na=False)
        for column in CLEANUP_MANIFEST_COLUMNS:
            if column not in df.columns:
                df[column] = ""
        return df[CLEANUP_MANIFEST_COLUMNS].astype("object")
    return pd.DataFrame(
        {column: pd.Series(dtype="object") for column in CLEANUP_MANIFEST_COLUMNS}
    )


def save_cleanup_manifest(path: Path, manifest: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest[CLEANUP_MANIFEST_COLUMNS].to_csv(path, index=False)


def cleanup_status_for(
    cleanup_manifest: pd.DataFrame,
    qualified_name: str,
) -> str:
    if cleanup_manifest.empty:
        return ""
    mask = cleanup_manifest["qualified_name"] == qualified_name
    if not mask.any():
        return ""
    return str(cleanup_manifest.loc[mask, "cleanup_status"].iloc[0])


def upsert_cleanup_row(
    cleanup_manifest: pd.DataFrame,
    row: dict,
) -> pd.DataFrame:
    cleanup_manifest = cleanup_manifest.astype("object")
    mask = cleanup_manifest["qualified_name"] == row["qualified_name"]
    if mask.any():
        index = cleanup_manifest.index[mask][0]
        for key, value in row.items():
            cleanup_manifest.at[index, key] = value
        return cleanup_manifest
    new_row = pd.DataFrame([row], columns=CLEANUP_MANIFEST_COLUMNS).astype("object")
    return pd.concat([cleanup_manifest, new_row], ignore_index=True)


def existing_attempts(
    cleanup_manifest: pd.DataFrame,
    qualified_name: str,
) -> int:
    if cleanup_manifest.empty:
        return 0
    mask = cleanup_manifest["qualified_name"] == qualified_name
    if not mask.any():
        return 0
    return parse_int(cleanup_manifest.loc[mask, "attempts"].iloc[0])


def is_system_managed_type(
    artifact_type: str,
    system_managed_types: set[str],
) -> bool:
    return artifact_type in system_managed_types


def build_cleanup_plan(
    eligible: pd.DataFrame,
    cleanup_manifest: pd.DataFrame,
    system_managed_types: set[str],
) -> pd.DataFrame:
    rows = []

    for _, row in eligible.iterrows():
        qualified_name = str(row["qualified_name"])
        artifact_type = str(row["artifact_type"])
        prior_status = cleanup_status_for(cleanup_manifest, qualified_name)
        size_bytes = parse_int(row["inventory_size_bytes"])
        system_managed = is_system_managed_type(
            artifact_type,
            system_managed_types,
        )
        cleanup_action = (
            "SKIP_SYSTEM_MANAGED"
            if system_managed
            else "DELETE"
        )

        rows.append(
            {
                "entity": str(row["entity"]),
                "project": str(row["project"]),
                "artifact_type": artifact_type,
                "collection": str(row["collection"]),
                "version": str(row["version"]),
                "qualified_name": qualified_name,
                "digest": str(row["digest"]),
                "size_bytes": size_bytes,
                "size_human": bytes_to_human(size_bytes),
                "drive_status": str(row["drive_status"]),
                "drive_verification_status": str(row["drive_verification_status"]),
                "cleanup_action": cleanup_action,
                "previous_cleanup_status": prior_status,
                "pending_cleanup": prior_status not in COMPLETED_CLEANUP_STATUSES,
            }
        )

    return pd.DataFrame(rows)


def artifact_exists(
    api: wandb.Api,
    qualified_name: str,
    artifact_type: str,
) -> bool:
    return bool(api.artifact_exists(qualified_name, type=artifact_type))


def fetch_artifact(
    api: wandb.Api,
    qualified_name: str,
    artifact_type: str,
):
    return api.artifact(qualified_name, type=artifact_type)


def validate_remote_artifact_against_archive(
    artifact,
    archive_row: pd.Series,
) -> tuple[bool, str]:
    expected_digest = str(archive_row["digest"]).strip()
    actual_digest = str(getattr(artifact, "digest", "") or "").strip()
    if expected_digest and actual_digest and expected_digest != actual_digest:
        return False, f"Digest mismatch: archive={expected_digest}, W&B={actual_digest}"

    expected_size = parse_int(archive_row["inventory_size_bytes"])
    actual_size = parse_int(getattr(artifact, "size", 0))
    if expected_size > 0 and actual_size > 0 and expected_size != actual_size:
        return False, f"Size mismatch: archive={expected_size}, W&B={actual_size}"
    return True, ""


def aliases_as_strings(artifact) -> list[str]:
    try:
        aliases = list(getattr(artifact, "aliases", []) or [])
    except Exception:
        aliases = []
    return [str(alias) for alias in aliases]


def deletion_result_row(
    archive_row: pd.Series,
    *,
    cleanup_status: str,
    attempts: int,
    aliases: list[str] | None = None,
    error: str = "",
    deleted_at: str = "",
    delete_aliases: bool = True,
) -> dict:
    return {
        "entity": str(archive_row["entity"]),
        "project": str(archive_row["project"]),
        "artifact_type": str(archive_row["artifact_type"]),
        "collection": str(archive_row["collection"]),
        "version": str(archive_row["version"]),
        "qualified_name": str(archive_row["qualified_name"]),
        "digest": str(archive_row["digest"]),
        "inventory_size_bytes": parse_int(archive_row["inventory_size_bytes"]),
        "inventory_file_count": parse_int(archive_row["inventory_file_count"]),
        "is_link": str(archive_row["is_link"]),
        "source_qualified_name": str(archive_row["source_qualified_name"]),
        "drive_status": str(archive_row["drive_status"]),
        "drive_verification_status": str(archive_row["drive_verification_status"]),
        "drive_path": str(archive_row["drive_path"]),
        "metadata_drive_path": str(archive_row["metadata_drive_path"]),
        "archive_transferred_at": str(archive_row["transferred_at"]),
        "archive_local_removed": str(archive_row["local_removed"]),
        "aliases_before_delete": json.dumps(aliases or [], ensure_ascii=False),
        "delete_aliases": delete_aliases,
        "cleanup_status": cleanup_status,
        "attempts": attempts,
        "error": error,
        "deleted_at": deleted_at,
        "updated_at": utc_now(),
    }


def delete_one_artifact(
    api: wandb.Api,
    archive_row: pd.Series,
    cleanup_manifest: pd.DataFrame,
    max_retries: int,
    retry_delay_seconds: float,
) -> tuple[pd.DataFrame, str]:
    qualified_name = str(archive_row["qualified_name"])
    artifact_type = str(archive_row["artifact_type"])
    attempts = existing_attempts(cleanup_manifest, qualified_name) + 1
    aliases: list[str] = []

    try:
        exists = artifact_exists(api, qualified_name, artifact_type)
    except Exception as exc:
        row = deletion_result_row(
            archive_row,
            cleanup_status="FAILED",
            attempts=attempts,
            error=f"[existence_check] {type(exc).__name__}: {exc}",
        )
        return upsert_cleanup_row(cleanup_manifest, row), "FAILED"

    if not exists:
        row = deletion_result_row(
            archive_row,
            cleanup_status="ALREADY_ABSENT",
            attempts=attempts,
            deleted_at=utc_now(),
        )
        return upsert_cleanup_row(cleanup_manifest, row), "ALREADY_ABSENT"

    try:
        artifact = fetch_artifact(api, qualified_name, artifact_type)
        aliases = aliases_as_strings(artifact)
        valid, validation_error = validate_remote_artifact_against_archive(
            artifact, archive_row
        )
        if not valid:
            row = deletion_result_row(
                archive_row,
                cleanup_status="SAFETY_BLOCKED",
                attempts=attempts,
                aliases=aliases,
                error=validation_error,
            )
            return upsert_cleanup_row(cleanup_manifest, row), "SAFETY_BLOCKED"
    except Exception as exc:
        row = deletion_result_row(
            archive_row,
            cleanup_status="FAILED",
            attempts=attempts,
            aliases=aliases,
            error=f"[fetch_or_validate] {type(exc).__name__}: {exc}",
        )
        return upsert_cleanup_row(cleanup_manifest, row), "FAILED"

    last_error = ""
    for retry_index in range(max_retries + 1):
        try:
            artifact.delete(delete_aliases=True)
            row = deletion_result_row(
                archive_row,
                cleanup_status="DELETED",
                attempts=attempts,
                aliases=aliases,
                deleted_at=utc_now(),
            )
            return upsert_cleanup_row(cleanup_manifest, row), "DELETED"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"

            if "cannot delete system managed artifact" in str(exc).lower():
                row = deletion_result_row(
                    archive_row,
                    cleanup_status="SKIPPED_SYSTEM_MANAGED",
                    attempts=attempts,
                    aliases=aliases,
                    error=(
                        "W&B reported that this is a system-managed "
                        "artifact and does not allow direct deletion."
                    ),
                    delete_aliases=False,
                )
                return (
                    upsert_cleanup_row(cleanup_manifest, row),
                    "SKIPPED_SYSTEM_MANAGED",
                )

            try:
                still_exists = artifact_exists(api, qualified_name, artifact_type)
                if not still_exists:
                    row = deletion_result_row(
                        archive_row,
                        cleanup_status="DELETED",
                        attempts=attempts,
                        aliases=aliases,
                        deleted_at=utc_now(),
                        error=(
                            "Delete response raised an exception, but a follow-up "
                            "existence check confirmed the artifact is absent. "
                            "Original error: " + last_error
                        ),
                    )
                    return upsert_cleanup_row(cleanup_manifest, row), "DELETED"
            except Exception:
                pass

            if retry_index < max_retries:
                time.sleep(retry_delay_seconds * (2 ** retry_index))
                try:
                    artifact = fetch_artifact(api, qualified_name, artifact_type)
                except Exception:
                    pass

    row = deletion_result_row(
        archive_row,
        cleanup_status="FAILED",
        attempts=attempts,
        aliases=aliases,
        error="[delete] " + last_error,
    )
    return upsert_cleanup_row(cleanup_manifest, row), "FAILED"


def mark_system_managed_artifacts(
    cleanup_manifest: pd.DataFrame,
    rows: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Record known system-managed artifacts as intentionally skipped."""
    count = 0

    for _, archive_row in rows.iterrows():
        qualified_name = str(archive_row["qualified_name"])
        prior_status = cleanup_status_for(cleanup_manifest, qualified_name)

        if prior_status == "SKIPPED_SYSTEM_MANAGED":
            continue

        attempts = existing_attempts(cleanup_manifest, qualified_name)
        row = deletion_result_row(
            archive_row,
            cleanup_status="SKIPPED_SYSTEM_MANAGED",
            attempts=attempts,
            aliases=[],
            error=(
                "Artifact type is recognized as W&B system-managed "
                "and is intentionally not deleted by this cleanup tool."
            ),
            delete_aliases=False,
        )
        cleanup_manifest = upsert_cleanup_row(cleanup_manifest, row)
        count += 1

    return cleanup_manifest, count



def print_plan_summary(
    plan: pd.DataFrame,
    selected: pd.DataFrame,
    mode: str,
) -> None:
    if plan.empty:
        system_managed_count = 0
        deletable_count = 0
        already_completed = 0
        pending_system_count = 0
        pending_delete_count = 0
        pending_delete_bytes = 0
    else:
        completed_mask = plan["previous_cleanup_status"].isin(
            COMPLETED_CLEANUP_STATUSES
        )
        system_mask = plan["cleanup_action"] == "SKIP_SYSTEM_MANAGED"
        delete_mask = plan["cleanup_action"] == "DELETE"

        system_managed_count = int(system_mask.sum())
        deletable_count = int(delete_mask.sum())
        already_completed = int(completed_mask.sum())
        pending_system_count = int((system_mask & ~completed_mask).sum())
        pending_delete_mask = delete_mask & ~completed_mask
        pending_delete_count = int(pending_delete_mask.sum())

        pending_delete_names = set(
            plan.loc[pending_delete_mask, "qualified_name"].astype(str)
        )
        pending_delete_rows = selected[
            selected["qualified_name"].isin(pending_delete_names)
        ]
        pending_delete_bytes = sum(
            parse_int(value)
            for value in pending_delete_rows["inventory_size_bytes"]
        )

    print("\n" + "=" * 72)
    print("W&B ARTIFACT CLEANUP PLAN")
    print("=" * 72)
    print(f"Eligible verified artifacts:     {len(plan):,}")
    print(f"User-managed / deletable:        {deletable_count:,}")
    print(f"System-managed / auto-skip:      {system_managed_count:,}")
    print(f"Already completed:               {already_completed:,}")
    print(f"Pending system-managed marking:  {pending_system_count:,}")
    print(f"Pending W&B deletions:           {pending_delete_count:,}")
    print(f"Pending deletable volume:        {bytes_to_human(pending_delete_bytes)}")
    print(f"Mode:                            {mode}")

    if pending_delete_count:
        print("\nFirst pending deletable artifacts:")
        for name in (
            plan.loc[
                (plan["cleanup_action"] == "DELETE")
                & ~plan["previous_cleanup_status"].isin(
                    COMPLETED_CLEANUP_STATUSES
                ),
                "qualified_name",
            ]
            .astype(str)
            .head(10)
        ):
            print(f"  {name}")


def save_reports(
    reports_dir: Path,
    plan: pd.DataFrame,
    cleanup_manifest: pd.DataFrame,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    plan.to_csv(reports_dir / "wandb_cleanup_plan.csv", index=False)

    if cleanup_manifest.empty:
        status_summary = pd.DataFrame(columns=["cleanup_status", "count"])
    else:
        status_summary = (
            cleanup_manifest["cleanup_status"]
            .value_counts(dropna=False)
            .rename_axis("cleanup_status")
            .reset_index(name="count")
        )

    status_summary.to_csv(
        reports_dir / "wandb_cleanup_status_summary.csv",
        index=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Safely delete only W&B artifact versions that were previously "
            "archived and independently verified on Google Drive."
        )
    )
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument(
        "--artifact-manifest",
        type=Path,
        default=Path("wandb_archive/manifests/artifacts_transfer_manifest.csv"),
    )
    parser.add_argument(
        "--cleanup-manifest",
        type=Path,
        default=Path("wandb_archive/manifests/wandb_cleanup_manifest.csv"),
    )
    parser.add_argument(
        "--archive-verification-summary",
        type=Path,
        default=Path("reports/archive_verification_summary.json"),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--artifact-type", type=str, default=None)
    parser.add_argument("--collection", type=str, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of pending artifact versions to show/delete in this execution.",
    )

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview cleanup only. This is also the default when --execute is not provided.",
    )
    mode.add_argument(
        "--execute",
        action="store_true",
        help="Actually soft-delete verified artifact versions from W&B.",
    )
    parser.add_argument(
        "--confirm",
        type=str,
        default="",
        help=f"Required with --execute. Must equal {EXECUTION_CONFIRMATION!r}.",
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-delay-seconds", type=float, default=2.0)
    args = parser.parse_args()

    config = load_yaml(args.config)
    projects = config.get("projects", [])
    if not projects:
        raise ValueError("No projects are configured.")

    cleanup_config = config.get("cleanup", {})
    configured_system_types = cleanup_config.get(
        "system_managed_artifact_types",
        sorted(DEFAULT_SYSTEM_MANAGED_ARTIFACT_TYPES),
    )
    system_managed_types = {str(value) for value in configured_system_types}
    if args.project and args.project not in projects:
        raise ValueError(
            f"Project {args.project!r} is not listed in config/config.yaml."
        )

    audit_summary = validate_final_archive_audit(args.archive_verification_summary)
    audited_projects = set(audit_summary.get("projects", []))
    configured_projects = set(projects)
    if not configured_projects.issubset(audited_projects):
        missing = sorted(configured_projects - audited_projects)
        raise RuntimeError(
            "Cleanup is blocked because some configured projects were not covered "
            "by the final archive audit:\n  " + "\n  ".join(missing)
        )

    artifact_manifest = load_artifact_manifest(args.artifact_manifest)
    cleanup_manifest = load_cleanup_manifest(args.cleanup_manifest)
    selected = eligible_artifacts(
        manifest=artifact_manifest,
        projects=projects,
        project_filter=args.project,
        artifact_type_filter=args.artifact_type,
        collection_filter=args.collection,
    )
    plan = build_cleanup_plan(selected, cleanup_manifest, system_managed_types)
    save_reports(args.reports_dir, plan, cleanup_manifest)

    mode_name = "EXECUTE" if args.execute else "DRY RUN"

    print("=" * 72)
    print("W&B PROJECT ARCHIVER — VERIFIED ARTIFACT CLEANUP")
    print("=" * 72)
    print(f"Projects configured: {len(projects)}")
    if args.project:
        print(f"Project filter: {args.project}")
    if args.artifact_type:
        print(f"Artifact type filter: {args.artifact_type}")
    if args.collection:
        print(f"Collection filter: {args.collection}")
    print(f"Final archive audit: {audit_summary.get('final_status')}")
    print(
        "Only artifacts with drive_status=VERIFIED and "
        "drive_verification_status=OK are eligible."
    )
    print(
        "Known system-managed types: "
        + ", ".join(sorted(system_managed_types))
    )

    print_plan_summary(plan, selected, mode_name)

    completed_names = set(
        cleanup_manifest.loc[
            cleanup_manifest["cleanup_status"].isin(
                COMPLETED_CLEANUP_STATUSES
            ),
            "qualified_name",
        ].astype(str)
    )

    remaining = selected[
        ~selected["qualified_name"].isin(completed_names)
    ].copy()

    system_pending = remaining[
        remaining["artifact_type"].isin(system_managed_types)
    ].copy()

    pending = remaining[
        ~remaining["artifact_type"].isin(system_managed_types)
    ].copy()

    if args.limit is not None:
        pending = pending.head(args.limit)

    if pending.empty and system_pending.empty:
        print("\nNo pending artifacts match the current cleanup selection.")
        print(f"Cleanup manifest: {args.cleanup_manifest}")
        return

    if not args.execute:
        print("\nDRY RUN ONLY")
        print("No W&B data was modified.")
        print(
            f"\nKnown system-managed artifacts that would be "
            f"recorded as skipped: {len(system_pending):,}"
        )
        print(
            f"User-managed artifact versions that would be "
            f"deleted: {len(pending):,}"
        )
        preview_bytes = sum(
            parse_int(value)
            for value in pending["inventory_size_bytes"]
        )
        print(f"Selected deletable volume: {bytes_to_human(preview_bytes)}")
        print(
            "\nUse --execute with the required confirmation token only after "
            "reviewing the cleanup plan."
        )
        print(f"\nRequired token:\n  {EXECUTION_CONFIRMATION}")
        return

    if args.confirm != EXECUTION_CONFIRMATION:
        raise RuntimeError(
            "Cleanup execution blocked.\n"
            "--execute requires:\n\n"
            f"  --confirm {EXECUTION_CONFIRMATION}"
        )

    print("\nEXECUTION MODE ENABLED")

    cleanup_manifest, skipped_now = mark_system_managed_artifacts(
        cleanup_manifest,
        system_pending,
    )

    if skipped_now:
        save_cleanup_manifest(args.cleanup_manifest, cleanup_manifest)
        print(
            f"Recorded {skipped_now:,} known system-managed artifact(s) "
            "as SKIPPED_SYSTEM_MANAGED."
        )

    print(
        "Only user-managed artifact versions selected below "
        "will be soft-deleted."
    )

    counts = {
        "DELETED": 0,
        "ALREADY_ABSENT": 0,
        "SKIPPED_SYSTEM_MANAGED": skipped_now,
        "FAILED": 0,
        "SAFETY_BLOCKED": 0,
    }

    api = wandb.Api(timeout=60) if not pending.empty else None

    try:
        progress = tqdm(
            pending.iterrows(),
            total=len(pending),
            desc="W&B cleanup",
            unit="artifact",
        )
        for _, archive_row in progress:
            cleanup_manifest, status = delete_one_artifact(
                api=api,
                archive_row=archive_row,
                cleanup_manifest=cleanup_manifest,
                max_retries=args.max_retries,
                retry_delay_seconds=args.retry_delay_seconds,
            )
            counts[status] = counts.get(status, 0) + 1
            save_cleanup_manifest(args.cleanup_manifest, cleanup_manifest)
            progress.set_postfix(status=status)

    except KeyboardInterrupt:
        save_cleanup_manifest(args.cleanup_manifest, cleanup_manifest)
        save_reports(args.reports_dir, plan, cleanup_manifest)
        print("\nCleanup interrupted by user.")
        print("Progress was saved. Run the same command again to resume.")
        sys.exit(130)

    save_cleanup_manifest(args.cleanup_manifest, cleanup_manifest)
    final_plan = build_cleanup_plan(selected, cleanup_manifest, system_managed_types)
    save_reports(args.reports_dir, final_plan, cleanup_manifest)

    print("\n" + "=" * 72)
    print("W&B CLEANUP EXECUTION SUMMARY")
    print("=" * 72)
    print(f"Deleted:                 {counts['DELETED']:,}")
    print(f"Already absent:          {counts['ALREADY_ABSENT']:,}")
    print(
        f"System-managed skipped:  "
        f"{counts['SKIPPED_SYSTEM_MANAGED']:,}"
    )
    print(f"Safety blocked:          {counts['SAFETY_BLOCKED']:,}")
    print(f"Failed:                  {counts['FAILED']:,}")
    print(f"\nCleanup manifest: {args.cleanup_manifest}")
    print(
        "\nW&B uses soft deletion for artifacts; physical storage reclamation "
        "is handled later by W&B garbage collection."
    )


if __name__ == "__main__":
    main()

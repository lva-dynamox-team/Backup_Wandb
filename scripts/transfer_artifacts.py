from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import wandb
import yaml
from tqdm import tqdm


MANIFEST_COLUMNS = [
    "entity", "project", "artifact_type", "collection", "version",
    "qualified_name", "digest", "inventory_size_bytes", "inventory_file_count",
    "is_link", "source_qualified_name", "batch_id", "local_payload_bytes",
    "local_file_count", "download_status", "local_verification_status",
    "drive_status", "drive_verification_status", "drive_path",
    "metadata_drive_path", "error", "transferred_at", "local_removed",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_config(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not cfg:
        raise ValueError("Configuration file is empty.")
    if not cfg.get("entity") or not cfg.get("projects"):
        raise ValueError("Configuration must define 'entity' and 'projects'.")
    return cfg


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=json_default)


def safe_component(value: str) -> str:
    raw = str(value)
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", raw).strip().rstrip(".")
    if not safe:
        safe = "_"
    reserved = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
    changed = safe != raw or safe.upper() in reserved
    if safe.upper() in reserved:
        safe = f"_{safe}"
    if changed:
        safe = f"{safe}__{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:8]}"
    return safe


def item_paths(item: dict, data_root: Path) -> tuple[Path, Path, str, str]:
    parts = [
        safe_component(item["entity"]),
        safe_component(item["project"]),
        safe_component(item["artifact_type"]),
        safe_component(item["collection"]),
    ]
    version = safe_component(item["version"])
    payload_rel = Path("artifacts", *parts, version)
    metadata_rel = Path("artifact_metadata", *parts, f"{version}.json")
    return data_root / payload_rel, data_root / metadata_rel, payload_rel.as_posix(), metadata_rel.as_posix()


def directory_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def load_inventory(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Artifact inventory not found: {path}. Run inventory.py first.")
    df = pd.read_csv(path, dtype="object", keep_default_na=False)
    required = {"entity", "project", "artifact_type", "collection", "version", "qualified_name", "size_bytes", "digest", "file_count", "is_link", "source_qualified_name"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError("Missing columns in artifacts.csv: " + ", ".join(sorted(missing)))
    df["size_bytes"] = pd.to_numeric(df["size_bytes"], errors="coerce").fillna(0).astype("int64")
    df["file_count"] = pd.to_numeric(df["file_count"], errors="coerce").fillna(0).astype("int64")
    return df


def load_global_manifest(path: Path) -> pd.DataFrame:
    if path.exists():
        df = pd.read_csv(path, dtype="object", keep_default_na=False)
        for c in MANIFEST_COLUMNS:
            if c not in df.columns:
                df[c] = ""
        return df[MANIFEST_COLUMNS].astype("object")
    return pd.DataFrame({c: pd.Series(dtype="object") for c in MANIFEST_COLUMNS})


def save_global_manifest(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def verified_names(manifest: pd.DataFrame) -> set[str]:
    if manifest.empty:
        return set()
    mask = (manifest["drive_status"] == "VERIFIED") & (manifest["drive_verification_status"] == "OK")
    return set(manifest.loc[mask, "qualified_name"].astype(str))


def upsert_verified_rows(manifest: pd.DataFrame, rows: list[dict]) -> pd.DataFrame:
    manifest = manifest.astype("object")
    for row in rows:
        mask = manifest["qualified_name"] == row["qualified_name"] if not manifest.empty else pd.Series(dtype=bool)
        if not manifest.empty and mask.any():
            idx = manifest.index[mask][0]
            for key, value in row.items():
                manifest.at[idx, key] = value
        else:
            manifest = pd.concat([manifest, pd.DataFrame([row], columns=MANIFEST_COLUMNS).astype("object")], ignore_index=True)
    return manifest


def resolve_rclone(executable: str) -> str:
    p = Path(executable)
    if p.is_absolute() or p.parent != Path("."):
        if not p.exists():
            raise RuntimeError(f"rclone executable not found: {p}")
        return str(p)
    found = shutil.which(executable)
    if not found:
        raise RuntimeError(f"rclone executable '{executable}' was not found in PATH.")
    return found


def remote_path(remote: str, root: str, *parts: str) -> str:
    items = [root.strip("/")] if root.strip("/") else []
    items.extend(str(p).strip("/") for p in parts if str(p).strip("/"))
    return f"{remote}:{'/'.join(items)}"


def run_command(command: list[str], description: str) -> bool:
    print(f"\n{description}")
    print(" ".join(command))
    result = subprocess.run(command, check=False)
    return result.returncode == 0


def load_batch(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_batch(batch_root: Path, batch: dict) -> None:
    save_json(batch_root / "batch_manifest.json", batch)


def find_existing_batch(staging_dir: Path) -> Path | None:
    batches_dir = staging_dir / "batches"
    if not batches_dir.exists():
        return None
    candidates = sorted(p.parent for p in batches_dir.glob("*/batch_manifest.json"))
    return candidates[0] if candidates else None


def make_batch(selected: pd.DataFrame, staging_dir: Path) -> tuple[Path, dict]:
    batch_id = "artifacts_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    batch_root = staging_dir / "batches" / batch_id
    batch_root.mkdir(parents=True, exist_ok=True)
    items = []
    for _, row in selected.iterrows():
        item = {
            "entity": str(row["entity"]), "project": str(row["project"]),
            "artifact_type": str(row["artifact_type"]), "collection": str(row["collection"]),
            "version": str(row["version"]), "qualified_name": str(row["qualified_name"]),
            "digest": str(row["digest"]), "size_bytes": int(row["size_bytes"]),
            "file_count": int(row["file_count"]), "is_link": str(row["is_link"]),
            "source_qualified_name": str(row["source_qualified_name"]),
            "status": "PENDING", "attempts": 0, "error": "",
            "local_payload_bytes": 0, "local_file_count": 0,
        }
        items.append(item)
    batch = {
        "batch_id": batch_id,
        "created_at": utc_now(),
        "expected_bytes": int(selected["size_bytes"].sum()),
        "items": items,
    }
    save_batch(batch_root, batch)
    return batch_root, batch


def posix_entry_to_local(root: Path, name: str) -> Path:
    return root.joinpath(*PurePosixPath(name).parts)


def verify_local_artifact(artifact, payload_dir: Path) -> tuple[int, int]:
    entries = artifact.manifest.entries
    missing = []
    size_mismatches = []
    for name, entry in entries.items():
        local_file = posix_entry_to_local(payload_dir, name)
        if not local_file.is_file():
            missing.append(name)
            continue
        expected_size = getattr(entry, "size", None)
        if expected_size is not None:
            try:
                expected_size = int(expected_size)
                if local_file.stat().st_size != expected_size:
                    size_mismatches.append((name, expected_size, local_file.stat().st_size))
            except (TypeError, ValueError):
                pass
    if missing or size_mismatches:
        details = []
        if missing:
            details.append(f"missing files={len(missing)} (e.g. {missing[:3]})")
        if size_mismatches:
            details.append(f"size mismatches={len(size_mismatches)} (e.g. {size_mismatches[:3]})")
        raise RuntimeError("Local artifact verification failed: " + "; ".join(details))
    actual_files = sum(1 for p in payload_dir.rglob("*") if p.is_file())
    actual_bytes = directory_size(payload_dir)
    return actual_files, actual_bytes


def artifact_metadata(artifact, item: dict, actual_files: int, actual_bytes: int) -> dict:
    logged_by_data = None
    try:
        run = artifact.logged_by()
        if run is not None:
            logged_by_data = {
                "entity": getattr(run, "entity", None),
                "project": getattr(run, "project", None),
                "run_id": getattr(run, "id", None),
                "run_name": getattr(run, "name", None),
            }
    except Exception as exc:
        logged_by_data = {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "archived_at": utc_now(),
        "qualified_name": artifact.qualified_name,
        "name": artifact.name,
        "entity": artifact.entity,
        "project": artifact.project,
        "type": artifact.type,
        "version": artifact.version,
        "digest": artifact.digest,
        "size_bytes": artifact.size,
        "file_count": artifact.file_count,
        "aliases": list(artifact.aliases or []),
        "is_link": artifact.is_link,
        "source_qualified_name": getattr(artifact, "source_qualified_name", None),
        "logged_by": logged_by_data,
        "inventory": item,
        "local_payload_bytes": actual_bytes,
        "local_file_count": actual_files,
    }


def download_batch(api: wandb.Api, batch_root: Path, batch: dict) -> bool:
    data_root = batch_root / "data"
    for item in tqdm(batch["items"], desc=f"Download [{batch['batch_id']}]", unit="artifact"):
        if item["status"] == "LOCAL_VERIFIED":
            payload_dir, metadata_file, _, _ = item_paths(item, data_root)
            if payload_dir.exists() and metadata_file.exists():
                continue
            item["status"] = "PENDING"
        item["attempts"] = int(item.get("attempts", 0)) + 1
        item["error"] = ""
        save_batch(batch_root, batch)
        payload_dir, metadata_file, _, _ = item_paths(item, data_root)
        if payload_dir.exists():
            shutil.rmtree(payload_dir)
        if metadata_file.exists():
            metadata_file.unlink()
        payload_dir.mkdir(parents=True, exist_ok=True)
        try:
            artifact = api.artifact(name=item["qualified_name"], type=item["artifact_type"])
            if item["digest"] and str(artifact.digest) != item["digest"]:
                raise RuntimeError(f"Artifact digest changed since inventory: inventory={item['digest']} current={artifact.digest}")
            artifact.download(root=payload_dir, skip_cache=True, allow_missing_references=False)
            actual_files, actual_bytes = verify_local_artifact(artifact, payload_dir)
            save_json(metadata_file, artifact_metadata(artifact, item, actual_files, actual_bytes))
            item["local_payload_bytes"] = actual_bytes
            item["local_file_count"] = actual_files
            item["status"] = "LOCAL_VERIFIED"
            save_batch(batch_root, batch)
        except Exception as exc:
            item["status"] = "FAILED"
            item["error"] = f"{type(exc).__name__}: {exc}"
            save_batch(batch_root, batch)
            print(f"\nFAILED: {item['qualified_name']}\n{item['error']}")
            print("The batch was kept locally. Re-run the same command to retry safely.")
            return False
    return True


def build_files_list(batch_root: Path, batch: dict, already_verified: set[str]) -> tuple[Path, list[dict]]:
    data_root = batch_root / "data"
    transfer_items = [i for i in batch["items"] if i["qualified_name"] not in already_verified and i["status"] == "LOCAL_VERIFIED"]
    files = []
    for item in transfer_items:
        payload_dir, metadata_file, _, _ = item_paths(item, data_root)
        for p in payload_dir.rglob("*"):
            if p.is_file():
                files.append(p.relative_to(data_root).as_posix())
        files.append(metadata_file.relative_to(data_root).as_posix())
    list_path = batch_root / "files_from.txt"
    list_path.write_text("\n".join(files) + ("\n" if files else ""), encoding="utf-8")
    return list_path, transfer_items


def rows_for_verified_batch(batch: dict, transfer_items: list[dict], drive_remote: str, drive_root: str) -> list[dict]:
    rows = []
    for item in transfer_items:
        parts = [safe_component(item["entity"]), safe_component(item["project"]), safe_component(item["artifact_type"]), safe_component(item["collection"])]
        version = safe_component(item["version"])
        rows.append({
            "entity": item["entity"], "project": item["project"], "artifact_type": item["artifact_type"],
            "collection": item["collection"], "version": item["version"], "qualified_name": item["qualified_name"],
            "digest": item["digest"], "inventory_size_bytes": item["size_bytes"], "inventory_file_count": item["file_count"],
            "is_link": item["is_link"], "source_qualified_name": item["source_qualified_name"], "batch_id": batch["batch_id"],
            "local_payload_bytes": item["local_payload_bytes"], "local_file_count": item["local_file_count"],
            "download_status": "OK", "local_verification_status": "OK", "drive_status": "VERIFIED",
            "drive_verification_status": "OK",
            "drive_path": remote_path(drive_remote, drive_root, "artifacts", *parts, version),
            "metadata_drive_path": remote_path(drive_remote, drive_root, "artifact_metadata", *parts, f"{version}.json"),
            "error": "", "transferred_at": utc_now(), "local_removed": False,
        })
    return rows


def upload_control_files(rclone: str, global_manifest_path: Path, batch_root: Path, inventory_path: Path, drive_remote: str, drive_root: str) -> bool:
    ok = run_command([rclone, "copyto", str(global_manifest_path), remote_path(drive_remote, drive_root, "manifests", "artifacts_transfer_manifest.csv")], "Uploading artifact transfer manifest...")
    ok = run_command([rclone, "copyto", str(batch_root / "batch_manifest.json"), remote_path(drive_remote, drive_root, "manifests", "artifact_batches", f"{batch_root.name}.json")], "Uploading batch manifest...") and ok
    if inventory_path.exists():
        ok = run_command([rclone, "copyto", str(inventory_path), remote_path(drive_remote, drive_root, "inventory", "artifacts.csv")], "Uploading artifact inventory...") and ok
    return ok


def transfer_batch(rclone: str, batch_root: Path, batch: dict, global_manifest: pd.DataFrame, global_manifest_path: Path, inventory_path: Path, drive_remote: str, drive_root: str) -> tuple[bool, pd.DataFrame]:
    verified = verified_names(global_manifest)
    list_path, transfer_items = build_files_list(batch_root, batch, verified)
    if not transfer_items:
        print("\nAll artifacts in the local batch are already marked VERIFIED.")
        if upload_control_files(rclone, global_manifest_path, batch_root, inventory_path, drive_remote, drive_root):
            shutil.rmtree(batch_root)
            return True, global_manifest
        return False, global_manifest
    data_root = batch_root / "data"
    destination = remote_path(drive_remote, drive_root)
    upload_ok = run_command([rclone, "copy", str(data_root), destination, "--files-from-raw", str(list_path), "--progress"], "Uploading artifact batch to Google Drive...")
    if not upload_ok:
        print("Upload failed. Local batch was preserved.")
        return False, global_manifest
    check_ok = run_command([rclone, "check", str(data_root), destination, "--files-from-raw", str(list_path), "--one-way"], "Verifying artifact batch on Google Drive...")
    if not check_ok:
        print("Remote verification failed. Local batch was preserved.")
        return False, global_manifest
    for item in transfer_items:
        item["status"] = "REMOTE_VERIFIED"
    save_batch(batch_root, batch)
    global_manifest = upsert_verified_rows(global_manifest, rows_for_verified_batch(batch, transfer_items, drive_remote, drive_root))
    save_global_manifest(global_manifest_path, global_manifest)
    if not upload_control_files(rclone, global_manifest_path, batch_root, inventory_path, drive_remote, drive_root):
        print("Data is verified on Drive, but a control-file upload failed. Local batch was preserved for safety.")
        return False, global_manifest
    # Mark local_removed before the final manifest upload; then remove data.
    names = {i["qualified_name"] for i in transfer_items}
    mask = global_manifest["qualified_name"].isin(names)
    global_manifest.loc[mask, "local_removed"] = True
    save_global_manifest(global_manifest_path, global_manifest)
    if not run_command([rclone, "copyto", str(global_manifest_path), remote_path(drive_remote, drive_root, "manifests", "artifacts_transfer_manifest.csv")], "Uploading final artifact manifest state..."):
        print("Final manifest upload failed. Local batch was preserved for safety.")
        global_manifest.loc[mask, "local_removed"] = False
        save_global_manifest(global_manifest_path, global_manifest)
        return False, global_manifest
    shutil.rmtree(batch_root)
    print("\nBatch uploaded, verified, recorded, and removed locally.")
    return True, global_manifest


def select_batch(pending: pd.DataFrame, budget_bytes: int, max_items: int, execution_limit: int | None) -> pd.DataFrame:
    selected_indices = []
    total = 0
    item_cap = max_items if execution_limit is None else min(max_items, execution_limit)
    for idx, row in pending.iterrows():
        size = int(row["size_bytes"])
        if selected_indices and (len(selected_indices) >= item_cap or total + size > budget_bytes):
            break
        if not selected_indices and size > budget_bytes:
            # Caller will decide whether this oversized artifact can fit on disk.
            selected_indices.append(idx)
            break
        selected_indices.append(idx)
        total += size
        if len(selected_indices) >= item_cap:
            break
    return pending.loc[selected_indices].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfer W&B artifacts to Google Drive in verified local batches.")
    parser.add_argument("--config", type=Path, default=Path("config/config.yaml"))
    parser.add_argument("--inventory", type=Path, default=Path("reports/artifacts.csv"))
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of new artifacts to process in this execution.")
    parser.add_argument("--project", type=str, default=None)
    parser.add_argument("--artifact-type", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    inventory = load_inventory(args.inventory)
    projects = list(cfg["projects"])
    if args.project:
        if args.project not in projects:
            raise ValueError(f"Project '{args.project}' is not listed in config/config.yaml.")
        projects = [args.project]
    inventory = inventory[inventory["project"].isin(projects)].copy()
    if args.artifact_type:
        inventory = inventory[inventory["artifact_type"] == args.artifact_type].copy()

    transfer_cfg = cfg.get("transfer", {})
    if not transfer_cfg.get("upload_to_drive", False):
        raise ValueError("transfer.upload_to_drive must be true.")
    staging_dir = Path(transfer_cfg.get("staging_dir", "wandb_staging")).expanduser()
    staging_dir.mkdir(parents=True, exist_ok=True)
    rclone = resolve_rclone(str(transfer_cfg.get("rclone_executable", "rclone")))
    drive_remote = str(transfer_cfg.get("drive_remote", "gdrive"))
    drive_root = str(transfer_cfg.get("drive_path", "WandB_Backup"))
    artifact_cfg = transfer_cfg.get("artifacts", {})
    batch_size_gb = float(artifact_cfg.get("batch_size_gb", 50))
    max_artifacts = int(artifact_cfg.get("max_artifacts_per_batch", 2000))
    min_free_gb = float(artifact_cfg.get("min_free_gb", 10))
    configured_budget = int(batch_size_gb * 1024**3)
    reserve_bytes = int(min_free_gb * 1024**3)

    archive_dir = Path(cfg.get("archive_dir", "wandb_archive"))
    global_manifest_path = archive_dir / "manifests" / "artifacts_transfer_manifest.csv"
    global_manifest = load_global_manifest(global_manifest_path)

    print("=" * 72)
    print("W&B PROJECT ARCHIVER — ARTIFACT TRANSFER")
    print("=" * 72)
    print(f"Projects: {len(projects)}")
    print(f"Inventory artifacts: {len(inventory):,}")
    print(f"Staging directory: {staging_dir}")
    print(f"Drive destination: {drive_remote}:{drive_root}")
    print(f"Batch target: {batch_size_gb:g} GB, max {max_artifacts:,} artifacts")
    print(f"Reserved free disk space: {min_free_gb:g} GB")
    print("W&B artifact cache: SKIPPED")
    print("No W&B data will be deleted.")

    api = wandb.Api(timeout=120)

    # Resume a prior incomplete batch first.
    existing_batch_root = find_existing_batch(staging_dir)
    if existing_batch_root:
        print(f"\nFound incomplete local batch: {existing_batch_root.name}")
        batch = load_batch(existing_batch_root / "batch_manifest.json")
        if args.dry_run:
            print("Dry-run: existing staged batch would be resumed first. No download or transfer performed.")
            return
        if not download_batch(api, existing_batch_root, batch):
            sys.exit(1)
        ok, global_manifest = transfer_batch(rclone, existing_batch_root, batch, global_manifest, global_manifest_path, args.inventory, drive_remote, drive_root)
        if not ok:
            sys.exit(1)

    processed = 0
    while True:
        verified = verified_names(global_manifest)
        pending = inventory[~inventory["qualified_name"].isin(verified)].copy()
        if pending.empty:
            print("\nAll selected artifacts are VERIFIED on Google Drive.")
            break
        if args.limit is not None and processed >= args.limit:
            print("\nExecution limit reached.")
            break

        free_bytes = shutil.disk_usage(staging_dir).free
        usable_free = free_bytes - reserve_bytes
        if usable_free <= 0:
            raise RuntimeError(f"Not enough free space. Free={free_bytes / 1024**3:.2f} GB; reserve={min_free_gb:.2f} GB.")
        budget = min(configured_budget, usable_free)
        remaining_limit = None if args.limit is None else args.limit - processed
        selected = select_batch(pending, budget, max_artifacts, remaining_limit)
        if selected.empty:
            raise RuntimeError("Could not select an artifact batch.")
        first_size = int(selected.iloc[0]["size_bytes"])
        if first_size > usable_free:
            raise RuntimeError(
                f"Next artifact is {first_size / 1024**3:.2f} GB but only {usable_free / 1024**3:.2f} GB is available after reserve."
            )

        print("\n" + "=" * 72)
        print("NEXT ARTIFACT BATCH")
        print("=" * 72)
        print(f"Artifacts: {len(selected):,}")
        print(f"Expected volume: {selected['size_bytes'].sum() / 1024**3:.3f} GB")
        print(f"Free disk before batch: {free_bytes / 1024**3:.2f} GB")

        if args.dry_run:
            print("\nFirst selected artifacts:")
            for name in selected["qualified_name"].head(10):
                print(f"  {name}")
            break

        batch_root, batch = make_batch(selected, staging_dir)
        if not download_batch(api, batch_root, batch):
            sys.exit(1)
        ok, global_manifest = transfer_batch(rclone, batch_root, batch, global_manifest, global_manifest_path, args.inventory, drive_remote, drive_root)
        if not ok:
            sys.exit(1)
        processed += len(selected)

    print("\n" + "=" * 72)
    print("ARTIFACT TRANSFER STATUS")
    print("=" * 72)
    print(f"Verified in manifest: {len(verified_names(global_manifest)):,}")
    print(f"Processed this execution: {processed:,}")
    print(f"Manifest: {global_manifest_path}")


if __name__ == "__main__":
    main()

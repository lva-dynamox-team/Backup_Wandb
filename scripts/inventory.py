from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import wandb
import yaml
from tqdm import tqdm


# ============================================================
# Utilities
# ============================================================


def bytes_to_human(num_bytes: int | float | None) -> str:
    """Convert a size in bytes to a human-readable string."""
    if num_bytes is None:
        return "0 B"

    size = float(num_bytes)

    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if abs(size) < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0

    return f"{size:.2f} EB"


def load_config(config_path: Path) -> dict:
    """Load the YAML configuration file."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path}\n"
            "Create config/config.yaml from config/example_config.yaml."
        )

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not config:
        raise ValueError("Configuration file is empty.")

    return config


def validate_config(config: dict) -> None:
    """Validate the minimum required configuration."""
    if not config.get("entity"):
        raise ValueError("Missing 'entity' in configuration.")

    projects = config.get("projects")

    if not projects:
        raise ValueError("No projects configured under 'projects'.")

    if not isinstance(projects, list):
        raise ValueError("'projects' must be a list.")


# ============================================================
# Run inventory
# ============================================================


def inventory_runs(
    api: wandb.Api,
    entity: str,
    project: str,
    include_run_files: bool,
) -> tuple[list[dict], list[dict]]:
    """
    Inventory all runs in a project.

    Returns
    -------
    run_rows
        One row per W&B run.

    run_file_rows
        One row per file associated with a W&B run.
    """

    run_rows: list[dict] = []
    run_file_rows: list[dict] = []

    project_path = f"{entity}/{project}"

    print(f"\nScanning runs: {project_path}")

    runs = api.runs(project_path)

    for run in tqdm(runs, desc=f"Runs [{project}]", unit="run"):
        run_file_count = 0
        run_files_bytes = 0

        if include_run_files:
            try:
                files = run.files(per_page=100)

                for file in files:
                    size_bytes = int(file.size or 0)

                    run_file_count += 1
                    run_files_bytes += size_bytes

                    run_file_rows.append(
                        {
                            "entity": entity,
                            "project": project,
                            "run_id": run.id,
                            "run_name": run.name,
                            "file_name": file.name,
                            "size_bytes": size_bytes,
                            "size_human": bytes_to_human(size_bytes),
                            "md5": getattr(file, "md5", None),
                            "mimetype": getattr(file, "mimetype", None),
                            "updated_at": getattr(file, "updated_at", None),
                        }
                    )

            except Exception as exc:
                print(
                    f"\n[WARNING] Could not inspect files for run "
                    f"{project}/{run.id}: {exc}"
                )

        run_rows.append(
            {
                "entity": entity,
                "project": project,
                "run_id": run.id,
                "run_name": run.name,
                "state": run.state,
                "created_at": getattr(run, "created_at", None),
                "user": getattr(run, "user", None),
                "group": getattr(run, "group", None),
                "job_type": getattr(run, "job_type", None),
                "sweep_name": getattr(run, "sweep_name", None),
                "tags": ",".join(run.tags or []),
                "url": run.url,
                "run_file_count": run_file_count,
                "run_files_bytes": run_files_bytes,
                "run_files_size": bytes_to_human(run_files_bytes),
            }
        )

    return run_rows, run_file_rows


# ============================================================
# Artifact inventory
# ============================================================


def inventory_artifacts(
    api: wandb.Api,
    entity: str,
    project: str,
) -> list[dict]:
    """
    Inventory artifact versions associated with a project.

    No artifact content is downloaded.
    """

    artifact_rows: list[dict] = []

    project_path = f"{entity}/{project}"

    print(f"\nScanning artifacts: {project_path}")

    try:
        artifact_types = api.artifact_types(project=project_path)

        for artifact_type in artifact_types:
            type_name = artifact_type.name

            print(f"  Artifact type: {type_name}")

            try:
                collections = artifact_type.collections(per_page=100)

                for collection in collections:
                    collection_name = collection.name

                    artifact_path = (
                        f"{entity}/{project}/{collection_name}"
                    )

                    try:
                        versions = api.artifacts(
                            type_name=type_name,
                            name=artifact_path,
                            per_page=100,
                        )

                        for artifact in versions:
                            size_bytes = int(artifact.size or 0)

                            artifact_rows.append(
                                {
                                    "entity": entity,
                                    "project": project,
                                    "artifact_type": type_name,
                                    "collection": collection_name,
                                    "name": artifact.name,
                                    "version": artifact.version,
                                    "qualified_name": artifact.qualified_name,
                                    "size_bytes": size_bytes,
                                    "size_human": bytes_to_human(size_bytes),
                                    "file_count": artifact.file_count,
                                    "digest": artifact.digest,
                                    "state": artifact.state,
                                    "created_at": artifact.created_at,
                                    "updated_at": artifact.updated_at,
                                    "aliases": ",".join(
                                        artifact.aliases or []
                                    ),
                                    "tags": ",".join(
                                        artifact.tags or []
                                    ),
                                    "is_link": artifact.is_link,
                                    "source_qualified_name": (
                                        artifact.source_qualified_name
                                    ),
                                }
                            )

                    except Exception as exc:
                        print(
                            f"\n[WARNING] Could not inspect artifact "
                            f"collection '{collection_name}': {exc}"
                        )

            except Exception as exc:
                print(
                    f"\n[WARNING] Could not inspect artifact type "
                    f"'{type_name}': {exc}"
                )

    except Exception as exc:
        print(
            f"\n[WARNING] Could not retrieve artifact types "
            f"for {project_path}: {exc}"
        )

    return artifact_rows


# ============================================================
# Project summary
# ============================================================


def build_project_summary(
    entity: str,
    project: str,
    run_rows: list[dict],
    run_file_rows: list[dict],
    artifact_rows: list[dict],
) -> dict:
    """Build project-level inventory statistics."""

    run_files_bytes = sum(
        row["size_bytes"] for row in run_file_rows
    )

    artifact_apparent_bytes = sum(
        row["size_bytes"] for row in artifact_rows
    )

    catalogued_bytes = (
        run_files_bytes + artifact_apparent_bytes
    )

    return {
        "entity": entity,
        "project": project,
        "run_count": len(run_rows),
        "run_file_count": len(run_file_rows),
        "run_files_bytes": run_files_bytes,
        "run_files_size": bytes_to_human(run_files_bytes),
        "artifact_version_count": len(artifact_rows),
        "artifact_apparent_bytes": artifact_apparent_bytes,
        "artifact_apparent_size": bytes_to_human(
            artifact_apparent_bytes
        ),
        "catalogued_bytes": catalogued_bytes,
        "catalogued_size": bytes_to_human(catalogued_bytes),
    }


# ============================================================
# Reporting
# ============================================================


def save_reports(
    reports_dir: Path,
    project_rows: list[dict],
    run_rows: list[dict],
    run_file_rows: list[dict],
    artifact_rows: list[dict],
) -> None:
    """Save inventory results to CSV files."""

    reports_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(project_rows).to_csv(
        reports_dir / "projects.csv",
        index=False,
    )

    pd.DataFrame(run_rows).to_csv(
        reports_dir / "runs.csv",
        index=False,
    )

    pd.DataFrame(run_file_rows).to_csv(
        reports_dir / "run_files.csv",
        index=False,
    )

    pd.DataFrame(artifact_rows).to_csv(
        reports_dir / "artifacts.csv",
        index=False,
    )

    print("\nReports saved to:")
    print(f"  {reports_dir / 'projects.csv'}")
    print(f"  {reports_dir / 'runs.csv'}")
    print(f"  {reports_dir / 'run_files.csv'}")
    print(f"  {reports_dir / 'artifacts.csv'}")


def print_summary(
    project_rows: list[dict],
    run_file_rows: list[dict],
    artifact_rows: list[dict],
) -> None:
    """Print a human-readable storage summary."""

    print("\n")
    print("=" * 70)
    print("W&B INVENTORY SUMMARY")
    print("=" * 70)

    for row in project_rows:
        print(f"\nProject: {row['entity']}/{row['project']}")
        print(f"  Runs:                {row['run_count']:,}")
        print(
            f"  Run files:           "
            f"{row['run_file_count']:,} "
            f"({row['run_files_size']})"
        )
        print(
            f"  Artifact versions:   "
            f"{row['artifact_version_count']:,}"
        )
        print(
            f"  Artifact volume*:    "
            f"{row['artifact_apparent_size']}"
        )
        print(
            f"  Catalogued volume*:  "
            f"{row['catalogued_size']}"
        )

    if run_file_rows:
        df_files = pd.DataFrame(run_file_rows)

        print("\n")
        print("=" * 70)
        print("TOP 10 LARGEST RUN FILES")
        print("=" * 70)

        largest_files = (
            df_files
            .sort_values("size_bytes", ascending=False)
            .head(10)
        )

        for _, row in largest_files.iterrows():
            print(
                f"{row['size_human']:>12}  "
                f"{row['project']}/{row['run_id']}  "
                f"{row['file_name']}"
            )

    if artifact_rows:
        df_artifacts = pd.DataFrame(artifact_rows)

        print("\n")
        print("=" * 70)
        print("TOP 10 LARGEST ARTIFACT VERSIONS")
        print("=" * 70)

        largest_artifacts = (
            df_artifacts
            .sort_values("size_bytes", ascending=False)
            .head(10)
        )

        for _, row in largest_artifacts.iterrows():
            print(
                f"{row['size_human']:>12}  "
                f"{row['artifact_type']:<15} "
                f"{row['qualified_name']}"
            )

    print("\n")
    print(
        "* Artifact and catalogued volumes are apparent volumes. "
        "They should not be interpreted as exact billable W&B storage."
    )


# ============================================================
# Main
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a read-only inventory of W&B projects, runs, "
            "run files, and artifacts."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config/config.yaml"),
        help=(
            "Path to the YAML configuration file "
            "(default: config/config.yaml)."
        ),
    )

    args = parser.parse_args()

    try:
        config = load_config(args.config)
        validate_config(config)

        entity = config["entity"]
        projects = config["projects"]

        reports_dir = Path(
            config.get("reports_dir", "reports")
        )

        inventory_config = config.get("inventory", {})

        include_runs = inventory_config.get(
            "include_runs",
            True,
        )

        include_run_files = inventory_config.get(
            "include_run_files",
            True,
        )

        include_artifacts = inventory_config.get(
            "include_artifacts",
            True,
        )

        print("=" * 70)
        print("W&B PROJECT ARCHIVER — INVENTORY")
        print("=" * 70)
        print(f"Entity: {entity}")
        print(f"Projects: {len(projects)}")
        print(f"Reports directory: {reports_dir}")
        print("\nREAD-ONLY MODE")
        print("No files will be downloaded or deleted.")

        api = wandb.Api(timeout=60)

        all_project_rows: list[dict] = []
        all_run_rows: list[dict] = []
        all_run_file_rows: list[dict] = []
        all_artifact_rows: list[dict] = []

        for project in projects:
            print("\n")
            print("#" * 70)
            print(f"PROJECT: {entity}/{project}")
            print("#" * 70)

            project_run_rows: list[dict] = []
            project_run_file_rows: list[dict] = []
            project_artifact_rows: list[dict] = []

            if include_runs:
                (
                    project_run_rows,
                    project_run_file_rows,
                ) = inventory_runs(
                    api=api,
                    entity=entity,
                    project=project,
                    include_run_files=include_run_files,
                )

            if include_artifacts:
                project_artifact_rows = inventory_artifacts(
                    api=api,
                    entity=entity,
                    project=project,
                )

            project_summary = build_project_summary(
                entity=entity,
                project=project,
                run_rows=project_run_rows,
                run_file_rows=project_run_file_rows,
                artifact_rows=project_artifact_rows,
            )

            all_project_rows.append(project_summary)
            all_run_rows.extend(project_run_rows)
            all_run_file_rows.extend(
                project_run_file_rows
            )
            all_artifact_rows.extend(
                project_artifact_rows
            )

        save_reports(
            reports_dir=reports_dir,
            project_rows=all_project_rows,
            run_rows=all_run_rows,
            run_file_rows=all_run_file_rows,
            artifact_rows=all_artifact_rows,
        )

        print_summary(
            project_rows=all_project_rows,
            run_file_rows=all_run_file_rows,
            artifact_rows=all_artifact_rows,
        )

        print("\nInventory completed successfully.")

    except KeyboardInterrupt:
        print("\nInventory interrupted by user.")
        sys.exit(130)

    except Exception as exc:
        print(f"\nERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
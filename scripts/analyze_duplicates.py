from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


# ============================================================
# Utilities
# ============================================================


def bytes_to_human(num_bytes: int | float | None) -> str:
    """Convert bytes to a human-readable representation."""
    if num_bytes is None:
        return "0 B"

    size = float(num_bytes)

    for unit in ["B", "KB", "MB", "GB", "TB", "PB"]:
        if abs(size) < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0

    return f"{size:.2f} EB"


def load_artifacts(path: Path) -> pd.DataFrame:
    """Load and validate artifacts.csv."""

    if not path.exists():
        raise FileNotFoundError(
            f"Artifact inventory not found: {path}\n"
            "Run scripts/inventory.py first."
        )

    df = pd.read_csv(path)

    required_columns = {
        "entity",
        "project",
        "artifact_type",
        "collection",
        "version",
        "qualified_name",
        "size_bytes",
        "digest",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            "Missing required columns in artifacts.csv: "
            + ", ".join(sorted(missing))
        )

    df["size_bytes"] = (
        pd.to_numeric(df["size_bytes"], errors="coerce")
        .fillna(0)
        .astype("int64")
    )

    # Normalize digests.
    df["digest"] = df["digest"].astype("string").str.strip()

    df.loc[
        df["digest"].isin(["", "nan", "None", "<NA>"]),
        "digest",
    ] = pd.NA

    return df


# ============================================================
# Summary calculations
# ============================================================


def calculate_duplicate_stats(df: pd.DataFrame) -> dict:
    """
    Calculate artifact-level duplication statistics.

    Duplicate versions are versions whose artifact digest has
    already appeared elsewhere in the analyzed group.
    """

    total_versions = len(df)
    total_apparent_bytes = int(df["size_bytes"].sum())

    valid = df.dropna(subset=["digest"]).copy()

    versions_with_digest = len(valid)

    if valid.empty:
        return {
            "artifact_versions": total_versions,
            "versions_with_digest": 0,
            "unique_digests": 0,
            "duplicate_versions": 0,
            "duplicate_groups": 0,
            "duplicate_version_percent": 0.0,
            "apparent_bytes": total_apparent_bytes,
            "unique_content_bytes": 0,
            "potential_duplicate_bytes": 0,
        }

    digest_counts = valid["digest"].value_counts()

    unique_digests = int(valid["digest"].nunique())

    duplicate_versions = (
        versions_with_digest - unique_digests
    )

    duplicate_groups = int(
        (digest_counts > 1).sum()
    )

    # For each digest, retain one apparent copy.
    # max() is used defensively in case reported sizes differ.
    unique_content_bytes = int(
        valid.groupby("digest")["size_bytes"]
        .max()
        .sum()
    )

    analyzable_apparent_bytes = int(
        valid["size_bytes"].sum()
    )

    potential_duplicate_bytes = max(
        0,
        analyzable_apparent_bytes - unique_content_bytes,
    )

    duplicate_percent = (
        100.0 * duplicate_versions / versions_with_digest
        if versions_with_digest
        else 0.0
    )

    return {
        "artifact_versions": total_versions,
        "versions_with_digest": versions_with_digest,
        "unique_digests": unique_digests,
        "duplicate_versions": duplicate_versions,
        "duplicate_groups": duplicate_groups,
        "duplicate_version_percent": duplicate_percent,
        "apparent_bytes": total_apparent_bytes,
        "unique_content_bytes": unique_content_bytes,
        "potential_duplicate_bytes": potential_duplicate_bytes,
    }


# ============================================================
# Project summary
# ============================================================


def build_project_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Generate duplicate statistics per W&B project."""

    rows = []

    for (entity, project), group in df.groupby(
        ["entity", "project"],
        dropna=False,
    ):
        stats = calculate_duplicate_stats(group)

        rows.append(
            {
                "entity": entity,
                "project": project,
                **stats,
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        result["apparent_size"] = result[
            "apparent_bytes"
        ].apply(bytes_to_human)

        result["unique_content_size"] = result[
            "unique_content_bytes"
        ].apply(bytes_to_human)

        result["potential_duplicate_size"] = result[
            "potential_duplicate_bytes"
        ].apply(bytes_to_human)

        result = result.sort_values(
            "potential_duplicate_bytes",
            ascending=False,
        )

    return result


# ============================================================
# Collection summary
# ============================================================


def build_collection_summary(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate duplicate statistics per artifact collection."""

    rows = []

    grouping = [
        "entity",
        "project",
        "artifact_type",
        "collection",
    ]

    for keys, group in df.groupby(
        grouping,
        dropna=False,
    ):
        stats = calculate_duplicate_stats(group)

        rows.append(
            {
                "entity": keys[0],
                "project": keys[1],
                "artifact_type": keys[2],
                "collection": keys[3],
                **stats,
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        result["apparent_size"] = result[
            "apparent_bytes"
        ].apply(bytes_to_human)

        result["unique_content_size"] = result[
            "unique_content_bytes"
        ].apply(bytes_to_human)

        result["potential_duplicate_size"] = result[
            "potential_duplicate_bytes"
        ].apply(bytes_to_human)

        result = result.sort_values(
            "potential_duplicate_bytes",
            ascending=False,
        )

    return result


# ============================================================
# Duplicate digest groups
# ============================================================


def build_duplicate_groups(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create one row for each digest occurring more than once.

    This analysis is global across all inventoried projects.
    """

    valid = df.dropna(subset=["digest"]).copy()

    if valid.empty:
        return pd.DataFrame()

    counts = valid["digest"].value_counts()

    duplicate_digests = counts[
        counts > 1
    ].index

    duplicate_df = valid[
        valid["digest"].isin(duplicate_digests)
    ]

    rows = []

    for digest, group in duplicate_df.groupby("digest"):
        occurrence_count = len(group)

        total_bytes = int(group["size_bytes"].sum())

        canonical_bytes = int(
            group["size_bytes"].max()
        )

        potential_duplicate_bytes = max(
            0,
            total_bytes - canonical_bytes,
        )

        examples = (
            group["qualified_name"]
            .dropna()
            .astype(str)
            .head(5)
            .tolist()
        )

        rows.append(
            {
                "digest": digest,
                "occurrences": occurrence_count,
                "projects": group["project"].nunique(),
                "collections": group[
                    "collection"
                ].nunique(),
                "artifact_types": ",".join(
                    sorted(
                        group["artifact_type"]
                        .dropna()
                        .astype(str)
                        .unique()
                    )
                ),
                "single_copy_bytes": canonical_bytes,
                "single_copy_size": bytes_to_human(
                    canonical_bytes
                ),
                "total_apparent_bytes": total_bytes,
                "total_apparent_size": bytes_to_human(
                    total_bytes
                ),
                "potential_duplicate_bytes":
                    potential_duplicate_bytes,
                "potential_duplicate_size":
                    bytes_to_human(
                        potential_duplicate_bytes
                    ),
                "examples": " | ".join(examples),
            }
        )

    result = pd.DataFrame(rows)

    if not result.empty:
        result = result.sort_values(
            "potential_duplicate_bytes",
            ascending=False,
        )

    return result


# ============================================================
# Individual duplicate versions
# ============================================================


def build_duplicate_versions(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return every artifact version participating in a duplicate
    digest group.
    """

    valid = df.dropna(subset=["digest"]).copy()

    if valid.empty:
        return pd.DataFrame()

    counts = valid["digest"].value_counts()

    duplicate_digests = counts[
        counts > 1
    ]

    duplicates = valid[
        valid["digest"].isin(duplicate_digests.index)
    ].copy()

    if duplicates.empty:
        return duplicates

    duplicates["digest_occurrences"] = (
        duplicates["digest"].map(duplicate_digests)
    )

    duplicates = duplicates.sort_values(
        [
            "digest",
            "entity",
            "project",
            "collection",
            "version",
        ]
    )

    duplicates["occurrence_index"] = (
        duplicates.groupby("digest").cumcount() + 1
    )

    # This does NOT mean that other versions should be deleted.
    # It simply indicates one possible physical copy if we later
    # build a deduplicated local archive.
    duplicates["canonical_copy_candidate"] = (
        duplicates["occurrence_index"] == 1
    )

    return duplicates


# ============================================================
# Terminal report
# ============================================================


def print_summary(
    df: pd.DataFrame,
    project_summary: pd.DataFrame,
    collection_summary: pd.DataFrame,
    duplicate_groups: pd.DataFrame,
) -> None:
    """Print duplication analysis to terminal."""

    global_stats = calculate_duplicate_stats(df)

    print("\n")
    print("=" * 72)
    print("W&B ARTIFACT DUPLICATION ANALYSIS")
    print("=" * 72)

    print(
        f"Artifact versions:            "
        f"{global_stats['artifact_versions']:,}"
    )

    print(
        f"Versions with digest:         "
        f"{global_stats['versions_with_digest']:,}"
    )

    print(
        f"Unique artifact digests:      "
        f"{global_stats['unique_digests']:,}"
    )

    print(
        f"Duplicate versions:           "
        f"{global_stats['duplicate_versions']:,}"
    )

    print(
        f"Duplicate digest groups:      "
        f"{global_stats['duplicate_groups']:,}"
    )

    print(
        f"Duplicate version rate:       "
        f"{global_stats['duplicate_version_percent']:.2f}%"
    )

    print(
        f"Apparent artifact volume:     "
        f"{bytes_to_human(global_stats['apparent_bytes'])}"
    )

    print(
        f"Unique artifact volume*:      "
        f"{bytes_to_human(global_stats['unique_content_bytes'])}"
    )

    print(
        f"Potential duplicate volume*:  "
        f"{bytes_to_human(global_stats['potential_duplicate_bytes'])}"
    )

    if not project_summary.empty:
        print("\n")
        print("=" * 72)
        print("BY PROJECT")
        print("=" * 72)

        for _, row in project_summary.iterrows():
            print(f"\n{row['project']}")

            print(
                f"  Versions:              "
                f"{row['artifact_versions']:,}"
            )

            print(
                f"  Unique digests:         "
                f"{row['unique_digests']:,}"
            )

            print(
                f"  Duplicate versions:     "
                f"{row['duplicate_versions']:,} "
                f"({row['duplicate_version_percent']:.2f}%)"
            )

            print(
                f"  Apparent volume:        "
                f"{row['apparent_size']}"
            )

            print(
                f"  Potential duplicates:   "
                f"{row['potential_duplicate_size']}"
            )

    if not collection_summary.empty:
        duplicated_collections = collection_summary[
            collection_summary[
                "potential_duplicate_bytes"
            ] > 0
        ].head(15)

        if not duplicated_collections.empty:
            print("\n")
            print("=" * 72)
            print("TOP COLLECTIONS BY POTENTIAL DUPLICATE VOLUME")
            print("=" * 72)

            for _, row in duplicated_collections.iterrows():
                print(
                    f"{row['potential_duplicate_size']:>12}  "
                    f"{row['project']} / "
                    f"{row['collection']}  "
                    f"[{row['duplicate_versions']:,} duplicate versions]"
                )

    if not duplicate_groups.empty:
        print("\n")
        print("=" * 72)
        print("TOP DUPLICATE DIGEST GROUPS")
        print("=" * 72)

        for _, row in duplicate_groups.head(10).iterrows():
            print(
                f"{row['potential_duplicate_size']:>12}  "
                f"{row['occurrences']:>5} occurrences  "
                f"{row['digest']}"
            )

    print("\n")
    print(
        "* 'Potential duplicate volume' is an estimate based on "
        "identical artifact digests."
    )
    print(
        "  It is NOT an estimate of W&B billable storage."
    )


# ============================================================
# Main
# ============================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze artifact-level duplication from a previously "
            "generated W&B inventory."
        )
    )

    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("reports/artifacts.csv"),
        help=(
            "Path to artifacts.csv "
            "(default: reports/artifacts.csv)"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help=(
            "Directory for generated reports "
            "(default: reports)"
        ),
    )

    args = parser.parse_args()

    print("=" * 72)
    print("W&B PROJECT ARCHIVER — DUPLICATION ANALYSIS")
    print("=" * 72)

    print(f"Input: {args.artifacts}")
    print("LOCAL ANALYSIS ONLY")
    print("No W&B requests, downloads, or deletions will be performed.")

    df = load_artifacts(args.artifacts)

    print(f"\nLoaded {len(df):,} artifact versions.")

    project_summary = build_project_summary(df)

    collection_summary = build_collection_summary(df)

    duplicate_groups = build_duplicate_groups(df)

    duplicate_versions = build_duplicate_versions(df)

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    project_summary.to_csv(
        args.output_dir / "artifact_duplicates_by_project.csv",
        index=False,
    )

    collection_summary.to_csv(
        args.output_dir / "artifact_duplicates_by_collection.csv",
        index=False,
    )

    duplicate_groups.to_csv(
        args.output_dir / "artifact_duplicate_groups.csv",
        index=False,
    )

    duplicate_versions.to_csv(
        args.output_dir / "artifact_duplicate_versions.csv",
        index=False,
    )

    print_summary(
        df=df,
        project_summary=project_summary,
        collection_summary=collection_summary,
        duplicate_groups=duplicate_groups,
    )

    print("\nReports saved to:")

    print(
        "  "
        + str(
            args.output_dir
            / "artifact_duplicates_by_project.csv"
        )
    )

    print(
        "  "
        + str(
            args.output_dir
            / "artifact_duplicates_by_collection.csv"
        )
    )

    print(
        "  "
        + str(
            args.output_dir
            / "artifact_duplicate_groups.csv"
        )
    )

    print(
        "  "
        + str(
            args.output_dir
            / "artifact_duplicate_versions.csv"
        )
    )

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
# W&B Project Archiver

A safe and reproducible workflow for **inventorying, backing up, verifying, and cleaning up Weights & Biases (W&B) projects**.

The main goal of this repository is to reduce W&B storage usage without losing the information required for future analyses, experiment reevaluation, or reproducibility.

> **Core safety rule:** data should only be removed from W&B after it has been archived, independently verified, and reviewed.

---

## Why this project exists

Machine Learning projects can accumulate a large amount of data in W&B, especially when they include:

- thousands of runs;
- multiple random seeds;
- metric histories;
- checkpoints;
- tensors and intermediate representations;
- evaluation outputs;
- datasets;
- tables and figures;
- other artifacts generated during training and evaluation.

Over time, artifact storage can become substantially larger than the metadata associated with the runs themselves.

This repository provides a structured workflow to:

1. understand what is stored in W&B;
2. identify the main storage consumers;
3. preserve run information and artifacts outside W&B;
4. transfer large data in controlled batches;
5. independently verify the archive;
6. safely remove only data that has already been verified.

---

# Workflow overview

The complete workflow is intentionally split into independent stages:

```text
┌──────────────────────┐
│         W&B          │
└──────────┬───────────┘
           │
           ▼
┌──────────────────────┐
│  1. INVENTORY        │
│                      │
│  Discover projects,  │
│  runs, run files,    │
│  artifacts and sizes │
└──────────┬───────────┘
           │
           ▼
     reports/*.csv
           │
           ▼
┌──────────────────────┐
│  2. RUN BACKUP       │
│                      │
│  Metadata, config,   │
│  summary, history,   │
│  and run files       │
└──────────┬───────────┘
           │
           ▼
     Google Drive
           │
           ▼
┌──────────────────────┐
│  3. ARTIFACT BACKUP  │
│                      │
│  Download in batches │
│  → upload to Drive   │
│  → verify            │
│  → remove staging    │
└──────────┬───────────┘
           │
           ▼
     Google Drive
           │
           ▼
┌──────────────────────┐
│  4. FINAL AUDIT      │
│                      │
│  Inventory           │
│     ↕                │
│  manifests           │
│     ↕                │
│  Google Drive        │
└──────────┬───────────┘
           │
           ▼
 SAFE_FOR_WANDB_CLEANUP
           │
           ▼
┌──────────────────────┐
│  5. W&B CLEANUP      │
│                      │
│  Dry run             │
│  → explicit confirm  │
│  → controlled delete │
└──────────────────────┘
```

The important point is that **backup, verification, and deletion are separate operations**.

A successful download never automatically triggers deletion from W&B.

---

# Repository structure

```text
wandb-project-archiver/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── config/
│   ├── example_config.yaml
│   └── config.yaml
│
├── scripts/
│   ├── inventory.py
│   ├── analyze_duplicates.py
│   ├── backup_runs.py
│   ├── transfer_artifacts.py
│   ├── verify_archive.py
│   └── cleanup_wandb.py
│
├── src/
│   └── wandb_archiver/
│
├── reports/
│   ├── projects.csv
│   ├── runs.csv
│   ├── run_files.csv
│   ├── artifacts.csv
│   ├── archive_verification_summary.json
│   ├── archive_verification_issues.csv
│   ├── archive_verification_by_project.csv
│   ├── wandb_cleanup_plan.csv
│   └── wandb_cleanup_status_summary.csv
│
└── wandb_archive/
    └── manifests/
        ├── runs_backup_manifest.csv
        ├── artifacts_transfer_manifest.csv
        └── wandb_cleanup_manifest.csv
```

`wandb_archive/`, staging directories, credentials, and large generated files should not be committed to Git.

---

# Requirements

The Python workflow primarily uses:

```text
wandb
pandas
pyarrow
tqdm
PyYAML
```

Artifact transfer and independent remote verification use **rclone**.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Authenticate with W&B:

```bash
wandb login
```

Check the authenticated account:

```bash
wandb status
```

Configure rclone separately and verify that the selected remote can access the desired Google Drive destination.

Example:

```bash
rclone lsd gdrive:
```

---

# Configuration

Create a local configuration file:

```text
config/config.yaml
```

Do not commit credentials or machine-specific secrets.

Example:

```yaml
entity: "your-wandb-entity"

projects:
  - "project-name-1"
  - "project-name-2"

archive_dir: "wandb_archive"
reports_dir: "reports"

inventory:
  include_runs: true
  include_run_files: true
  include_artifacts: true
  include_artifact_versions: true

backup:
  metadata: true
  config: true
  summary: true
  history: true
  run_files: true
  artifacts: true

history:
  format: "parquet"

download:
  overwrite: false
  resume: true

transfer:
  staging_dir: "C:/path/to/wandb_staging"

  # Optional when rclone is not available in PATH.
  rclone_executable: "C:/path/to/rclone.exe"

  upload_to_drive: true
  drive_remote: "gdrive"
  drive_path: "WandB_Backup"

  verify_remote: true
  remove_local_after_verification: true

  runs:
    batch_size_gb: 2
    max_runs_per_batch: 500

  artifacts:
    batch_size_gb: 50
    max_artifacts_per_batch: 2000
    min_free_gb: 10
```

For Windows, a short staging path is recommended because some W&B artifacts may contain deeply nested directories.

---

# Step 1 — Inventory W&B

Run:

```bash
python scripts/inventory.py
```

This stage is **read-only**.

It inventories:

- projects;
- runs;
- run-associated files;
- artifact collections;
- artifact versions;
- artifact types;
- file counts;
- apparent sizes;
- digests.

Typical outputs:

```text
reports/projects.csv
reports/runs.csv
reports/run_files.csv
reports/artifacts.csv
```

The inventory is the reference used by all later stages.

## Important note about storage size

Artifact sizes reported through the W&B API should be interpreted as **apparent storage**.

W&B may internally deduplicate files or use references, so the inventory is useful for understanding scale and selecting data, but it should not automatically be interpreted as the exact billable storage value.

---

# Optional — Analyze artifact duplicates

Before transferring a very large archive, duplicate analysis can help determine whether different artifact versions contain identical content.

Run:

```bash
python scripts/analyze_duplicates.py
```

Possible reports include:

```text
reports/artifact_duplicates_by_project.csv
reports/artifact_duplicates_by_collection.csv
reports/artifact_duplicate_groups.csv
reports/artifact_duplicate_versions.csv
```

This step is optional and does not modify W&B.

---

# Step 2 — Back up runs

Run data is backed up separately from W&B artifacts.

Run:

```bash
python scripts/backup_runs.py
```

The run backup can preserve:

```text
Run metadata
Configuration
Summary metrics
Metric history
Run-associated files
```

Metric histories are stored in an efficient tabular format such as Parquet whenever possible.

The backup is transferred to Google Drive in batches:

```text
W&B
 ↓
temporary local files
 ↓
rclone copy
 ↓
Google Drive
 ↓
rclone check
 ↓
manifest update
 ↓
remove verified local staging
```

The corresponding state is stored in:

```text
wandb_archive/manifests/runs_backup_manifest.csv
```

The manifest makes the process resumable. Already verified runs are skipped when the script is restarted.

---

# Step 3 — Transfer artifacts

Artifacts are typically the largest part of the archive and are transferred using a staging workflow.

Run:

```bash
python scripts/transfer_artifacts.py
```

The script:

1. selects artifact versions that are not yet verified;
2. calculates a safe batch size;
3. downloads artifacts from W&B;
4. verifies the downloaded artifact contents locally;
5. uploads the batch to Google Drive;
6. runs an independent `rclone check`;
7. updates the artifact transfer manifest;
8. uploads control files;
9. removes the local batch only after successful verification.

The artifact transfer manifest is:

```text
wandb_archive/manifests/artifacts_transfer_manifest.csv
```

## Artifact staging

The temporary structure is similar to:

```text
STAGING_DIR/
└── batches/
    └── BATCH_ID/
        ├── batch_manifest.json
        ├── files_from.txt
        └── data/
```

This allows a machine with substantially less free disk space than the full W&B archive to process the archive safely in bounded batches.

## Disk-space protection

The effective artifact batch size is limited by:

```text
configured batch size
available disk space
minimum free-space reserve
maximum artifacts per batch
```

## Avoiding duplicate local storage

Artifact downloads bypass the normal W&B artifact cache during staging, avoiding a second large local copy of the same payload.

---

# Artifact filters

The transfer and cleanup workflows support filters.

Examples:

```bash
python scripts/transfer_artifacts.py --project PROJECT_NAME
```

```bash
python scripts/transfer_artifacts.py --artifact-type tensor
```

```bash
python scripts/transfer_artifacts.py --limit 2
```

A small `--limit` is strongly recommended when validating a new setup.

Example:

```bash
python scripts/transfer_artifacts.py --artifact-type tensor --limit 2 --dry-run
```

Then:

```bash
python scripts/transfer_artifacts.py --artifact-type tensor --limit 2
```

---

# Google Drive archive structure

A typical remote structure is:

```text
WandB_Backup/
│
├── projects/
│   └── ENTITY/
│       └── PROJECT/
│           └── RUN_ID/
│               ├── metadata.json
│               ├── config.json
│               ├── summary.json
│               ├── history.parquet
│               └── files/
│
├── artifacts/
│   └── ENTITY/
│       └── PROJECT/
│           └── ARTIFACT_TYPE/
│               └── COLLECTION/
│                   └── VERSION/
│                       └── artifact payload
│
├── artifact_metadata/
│   └── ENTITY/
│       └── PROJECT/
│           └── ARTIFACT_TYPE/
│               └── COLLECTION/
│                   └── VERSION.json
│
├── inventory/
│   └── artifacts.csv
│
└── manifests/
    ├── runs_backup_manifest.csv
    ├── artifacts_transfer_manifest.csv
    └── artifact_batches/
```

Artifact metadata preserves information such as:

```text
entity
project
artifact type
collection
version
qualified name
digest
size
file count
aliases
source information
logging run information
```

This keeps the archive understandable even outside the W&B interface.

---

# Step 4 — Final archive verification

A successful transfer is not considered sufficient by itself.

Before any cleanup, run:

```bash
python scripts/verify_archive.py
```

The final verifier performs two layers of checks.

## 1. Local consistency audit

It compares:

```text
run inventory
    ↕
run backup manifest
```

and:

```text
artifact inventory
    ↕
artifact transfer manifest
```

A local-only check is available with:

```bash
python scripts/verify_archive.py --skip-remote
```

This is useful for quickly testing manifest consistency.

However, **a local-only audit is not sufficient for W&B cleanup**.

## 2. Independent Google Drive audit

The normal command:

```bash
python scripts/verify_archive.py
```

recursively inspects the remote backup without downloading the complete payload again.

It checks:

```text
run counts
artifact counts
remote file counts
remote byte totals
artifact metadata files
control files
manifest consistency
missing items
unexpected states
```

Reports are written to:

```text
reports/archive_verification_summary.json
reports/archive_verification_issues.csv
reports/archive_verification_by_project.csv
```

The required final result is:

```text
FINAL STATUS: SAFE FOR W&B CLEANUP
```

Internally, this is recorded as:

```text
SAFE_FOR_WANDB_CLEANUP
```

The cleanup script refuses to execute if this safety gate has not been reached.

---

# Step 5 — Clean up W&B

Cleanup is intentionally separated from all backup code.

Always start with:

```bash
python scripts/cleanup_wandb.py --dry-run
```

Nothing is deleted without explicit execution mode.

## Cleanup safety gates

An artifact is only eligible for deletion when:

```text
drive_status = VERIFIED
```

and:

```text
drive_verification_status = OK
```

The cleanup script also requires:

```text
SAFE_FOR_WANDB_CLEANUP
```

from the independent final audit.

Before deleting each artifact, the script queries W&B again and checks its current identity against the archived record, including:

```text
qualified name
artifact type
digest
size
```

A mismatch blocks deletion for that artifact.

## Small cleanup test

Always validate cleanup with a small limit first:

```bash
python scripts/cleanup_wandb.py \
  --artifact-type tensor \
  --limit 2 \
  --dry-run
```

Then, after reviewing the plan:

```bash
python scripts/cleanup_wandb.py \
  --artifact-type tensor \
  --limit 2 \
  --execute \
  --confirm DELETE_VERIFIED_ARTIFACTS
```

Windows PowerShell:

```powershell
python scripts/cleanup_wandb.py `
  --artifact-type tensor `
  --limit 2 `
  --execute `
  --confirm DELETE_VERIFIED_ARTIFACTS
```

## Explicit deletion confirmation

Real deletion requires both:

```text
--execute
```

and:

```text
--confirm DELETE_VERIFIED_ARTIFACTS
```

This is intentionally verbose to reduce the risk of accidental execution.

## Cleanup manifest

Cleanup progress is recorded in:

```text
wandb_archive/manifests/wandb_cleanup_manifest.csv
```

Important statuses include:

```text
DELETED
ALREADY_ABSENT
SKIPPED_SYSTEM_MANAGED
SAFETY_BLOCKED
FAILED
```

The manifest is saved after each processed artifact, allowing cleanup to resume safely after interruption.

---

# System-managed W&B artifacts

Some artifact types are created and managed internally by W&B.

Examples include:

```text
wandb-history
wandb-events
```

These cannot necessarily be deleted through the normal artifact API.

The cleanup script recognizes them and records:

```text
SKIPPED_SYSTEM_MANAGED
```

instead of treating them as normal failures.

The cleanup code also recognizes the W&B response:

```text
cannot delete system managed artifact
```

and classifies the item appropriately.

---

# Recommended cleanup strategy

For a large archive, do not immediately delete every artifact in one command.

A safer sequence is:

```text
1. small test
2. verify result in W&B
3. clean one project
4. review cleanup manifest
5. continue with the next project
```

Example:

```bash
python scripts/cleanup_wandb.py \
  --project PROJECT_NAME \
  --dry-run
```

Then:

```bash
python scripts/cleanup_wandb.py \
  --project PROJECT_NAME \
  --execute \
  --confirm DELETE_VERIFIED_ARTIFACTS
```

Artifact-type and project filters can be combined.

---

# Resume behavior

The workflow is designed to be restartable.

## Run backup

Already verified runs are skipped.

## Artifact transfer

Already verified artifacts are skipped. Incomplete staging batches can be detected and resumed.

## Cleanup

Entries already classified as completed are not processed as normal deletions again:

```text
DELETED
ALREADY_ABSENT
SKIPPED_SYSTEM_MANAGED
```

This allows long operations to be interrupted and restarted without starting from zero.

---

# Manifests

Manifests are central to the safety model and should be preserved with the archive.

## Run backup manifest

```text
wandb_archive/manifests/runs_backup_manifest.csv
```

Tracks run backup and remote verification state.

## Artifact transfer manifest

```text
wandb_archive/manifests/artifacts_transfer_manifest.csv
```

Tracks fields such as:

```text
qualified_name
digest
inventory_size_bytes
inventory_file_count
download_status
local_verification_status
drive_status
drive_verification_status
drive_path
metadata_drive_path
transferred_at
local_removed
```

## Cleanup manifest

```text
wandb_archive/manifests/wandb_cleanup_manifest.csv
```

Tracks:

```text
qualified_name
digest
aliases before deletion
cleanup status
attempt count
error
deletion timestamp
```

The cleanup manifest distinguishes between successful deletions, already absent artifacts, W&B-managed artifacts, safety blocks, and real failures.

---

# Reproducibility

The objective is not simply to move bytes out of W&B.

The archive should preserve enough context to keep previous experiments useful after cleanup.

Whenever possible, preserve:

```text
Run ID
Run name
Project
Entity
Experiment configuration
Random seed
Dataset configuration
Model configuration
Training configuration
Summary metrics
Metric history
Artifact qualified name
Artifact version
Artifact digest
Artifact metadata
Relevant payload files
```

This supports:

- rebuilding result tables;
- recomputing statistics;
- comparing experiments;
- generating new plots;
- reevaluating models;
- identifying previous configurations;
- investigating old results;
- reproducing analyses without relying entirely on W&B storage.

---

# Safety principles

## Never store credentials in the repository

Do not hard-code:

```text
WANDB_API_KEY
Google OAuth client secrets
rclone tokens
```

Use W&B authentication and local rclone configuration instead.

## Never combine backup and deletion

Backup scripts do not delete W&B data.

Cleanup is a separate stage with a separate command.

## Never delete before independent verification

The intended sequence is:

```text
INVENTORY
   ↓
BACKUP
   ↓
REMOTE VERIFICATION
   ↓
FINAL AUDIT
   ↓
DRY RUN
   ↓
EXPLICIT CLEANUP
```

## Do not delete local staging before Drive verification

Large artifact batches are removed locally only after remote transfer verification succeeds.

## Keep manifests

The payload is only part of the archive. Manifests preserve the relationship between W&B objects and their archived representations.

---

# Typical complete execution

```bash
# 1. Inventory
python scripts/inventory.py

# 2. Optional duplicate analysis
python scripts/analyze_duplicates.py

# 3. Back up runs
python scripts/backup_runs.py

# 4. Transfer artifacts
python scripts/transfer_artifacts.py

# 5. Independent final verification
python scripts/verify_archive.py

# 6. Preview cleanup
python scripts/cleanup_wandb.py --dry-run

# 7. Perform controlled cleanup
python scripts/cleanup_wandb.py \
  --execute \
  --confirm DELETE_VERIFIED_ARTIFACTS
```

For large W&B workspaces, project and artifact-type filters are recommended during transfer and cleanup.

---

# Troubleshooting

## `cannot delete system managed artifact`

This means W&B manages that artifact internally.

The cleanup tool should classify it as:

```text
SKIPPED_SYSTEM_MANAGED
```

Do not force-delete system-managed objects.

## Duplicate filenames on Google Drive

Google Drive can contain multiple files with the same filename inside a folder.

If the final verifier reports a remote file-count or byte-count mismatch, inspect the affected directory with:

```bash
rclone lsl "gdrive:WandB_Backup/path/to/artifact/version"
```

After correcting the remote anomaly, rerun:

```bash
python scripts/verify_archive.py
```

Cleanup should only continue after the audit returns:

```text
SAFE FOR W&B CLEANUP
```

## Interrupted artifact transfer

Run the same transfer command again. The transfer manifest and batch state prevent completed work from starting again unnecessarily.

## Interrupted cleanup

Run the same cleanup command again. The cleanup manifest is written continuously and completed entries are skipped.

## `rclone` is not found

Add rclone to `PATH` or configure its executable explicitly:

```yaml
transfer:
  rclone_executable: "C:/path/to/rclone.exe"
```

---

# Current implementation status

- [x] Project inventory
- [x] Run inventory
- [x] Run file inventory
- [x] Artifact inventory
- [x] Artifact version inventory
- [x] Storage estimation
- [x] Artifact digest analysis
- [x] Duplicate analysis
- [x] Run metadata backup
- [x] Configuration backup
- [x] Summary backup
- [x] Metric history backup
- [x] Run file backup
- [x] Batched Google Drive transfer
- [x] Artifact download
- [x] Artifact metadata preservation
- [x] Artifact transfer verification
- [x] Resume support
- [x] Backup manifests
- [x] Independent final archive verification
- [x] Verification reports
- [x] Cleanup dry run
- [x] Explicit cleanup confirmation
- [x] Per-artifact cleanup manifest
- [x] System-managed artifact handling
- [x] Controlled W&B artifact cleanup

---

# General principle

The goal is to transform W&B experiment data into a **structured, auditable, verifiable, and reusable archive**.

The intended end state is:

```text
W&B remains useful for experiment navigation
+
large research data is preserved externally
+
archive integrity can be independently verified
+
storage can be cleaned up without sacrificing future analyses
```

> **Main rule:** never remove data from W&B unless the corresponding archive has been created, independently verified, and reviewed.

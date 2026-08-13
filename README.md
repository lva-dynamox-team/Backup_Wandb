# W&B Project Archiver

Tools for **inventorying, backing up, verifying, and archiving Weights & Biases (W&B) projects**.

The goal of this repository is to provide a structured and reproducible way to archive experiments stored in W&B while preserving the information required for future analyses and experiment reevaluation.

> **Important:** the workflow is intentionally divided into separate **inventory**, **backup**, **verification**, and **cleanup** stages. No data should be removed from W&B before the corresponding local backup has been completed and verified.

---

## Motivation

Machine Learning projects can accumulate a significant amount of data in W&B, especially when they involve:

- large numbers of experiments;
- multiple random seeds;
- frequent checkpoints;
- model artifacts;
- datasets;
- images and tables;
- metric histories;
- files generated during runs.

As a project grows, W&B storage usage may become substantial and lead to additional costs.

This repository provides a safe workflow to:

1. understand **what is consuming storage**;
2. identify which information should be preserved;
3. create a structured local backup;
4. verify the integrity of the backup;
5. support controlled removal of data from W&B.

---

## Workflow

The process is divided into independent stages:

```text
W&B
 │
 ▼
[1] INVENTORY
 │
 │  Analyze projects, runs, files, and artifacts
 │
 ▼
inventory.csv
 │
 ▼
[2] BACKUP
 │
 │  Download selected data
 │
 ▼
Local Archive
 │
 ▼
[3] VERIFY
 │
 │  Check files, sizes, and backup integrity
 │
 ▼
manifest.csv
 │
 ▼
[4] CLEANUP
 │
 │  Identify data that can safely be removed
 │
 ▼
W&B storage reduction
```

Deletion should always be handled **separately** from the download process.

---

## 1. Inventory

The first stage **does not download or delete any data**.

Its purpose is to produce a detailed inventory of the data currently stored in W&B.

The inventory should include information such as:

- projects;
- number of runs;
- size of run-associated files;
- number and size of artifacts;
- artifact types;
- artifact versions;
- largest files;
- largest artifacts;
- runs responsible for the largest storage usage.

Example output:

```text
Project: bearing-fault-str

Runs:                     3245

Run files:              312 GB

Artifacts:
    model:              1.21 TB
    dataset:             280 GB
    run_table:            48 GB
    other:                 9 GB

Total apparent storage: 1.85 TB
```

A structured file such as:

```text
inventory.csv
```

will also be generated, allowing storage usage to be filtered, sorted, and analyzed.

---

## 2. Backup

After reviewing the inventory, relevant data can be archived locally.

Depending on the project, the backup may include:

### Run metadata

- Run ID
- Run name
- Project
- Entity
- Group
- Job type
- Tags
- State
- Creation date

### Configuration

All parameters stored in:

```python
run.config
```

For example:

- seed;
- learning rate;
- batch size;
- model architecture;
- transformations;
- dataset;
- data split;
- hyperparameters.

### Summary metrics

Final or aggregated values stored in:

```python
run.summary
```

For example:

- best validation score;
- AUROC;
- accuracy;
- loss;
- class-specific metrics.

### Metric history

Complete metric history recorded throughout training:

```text
epoch
train_loss
val_loss
train_auroc
val_auroc
...
```

Whenever possible, metric histories should be stored using efficient tabular formats such as:

```text
.parquet
```

### Run files

Files associated with individual runs, such as:

- logs;
- figures;
- tables;
- results;
- configuration files;
- checkpoints;
- auxiliary files.

### Artifacts

Artifacts registered in W&B, such as:

- models;
- checkpoints;
- datasets;
- processed datasets;
- evaluation results;
- tables.

---

## Backup structure

The proposed local archive structure is:

```text
wandb_archive/
│
├── inventory/
│   ├── projects.csv
│   ├── runs.csv
│   ├── artifacts.csv
│   └── storage_summary.csv
│
├── projects/
│   │
│   └── PROJECT_NAME/
│       │
│       ├── runs/
│       │   │
│       │   └── RUN_ID/
│       │       ├── metadata.json
│       │       ├── config.json
│       │       ├── summary.json
│       │       ├── history.parquet
│       │       │
│       │       └── files/
│       │
│       └── artifacts/
│           │
│           └── ARTIFACT_NAME/
│               ├── v0/
│               ├── v1/
│               └── ...
│
└── manifests/
    ├── backup_manifest.csv
    └── verification_manifest.csv
```

This structure is intended to preserve a clear relationship between:

```text
Project → Run → Files
```

and:

```text
Project → Artifact → Version
```

---

## 3. Verification

The backup must be verified before any data is removed from W&B.

Whenever possible, the verification stage should check:

- file existence;
- file size;
- number of files;
- download status;
- downloaded artifacts;
- processed runs;
- incomplete downloads;
- missing files.

A `manifest` will be used to record the status of each item.

Example:

```text
project,run_id,type,name,size,status,local_path
STR,abc123,run_file,config.yaml,3421,OK,...
STR,abc123,history,history.parquet,829322,OK,...
STR,def456,artifact,model:v12,1838292931,OK,...
```

Possible statuses may include:

```text
OK
MISSING
FAILED
SKIPPED
NOT_DOWNLOADED
```

---

## 4. Cleanup

Removing data from W&B should be treated as an independent stage.

The recommended workflow is:

```text
DOWNLOAD
   ↓
VERIFY
   ↓
REVIEW
   ↓
DRY RUN
   ↓
DELETE
```

Backup scripts should **never automatically delete data after downloading it**.

The cleanup stage may later support strategies such as:

- removing intermediate checkpoints;
- removing old artifact versions;
- retaining only selected models;
- removing unnecessary large files;
- fully preserving metrics and configurations;
- retaining only checkpoints associated with selected or best-performing models.

---

## Reproducibility

One of the main goals of this project is to ensure that experiments remain analyzable even after their data has been removed from W&B.

Whenever possible, the following information should therefore be preserved:

```text
Run ID
Experiment configuration
Random seed
Dataset configuration
Model configuration
Training configuration
Summary metrics
Metric history
Relevant checkpoints
Artifact metadata
```

This should make it possible to:

- reconstruct result tables;
- compare experiments;
- recompute statistics;
- generate new figures;
- identify the best configurations;
- reevaluate previous experiments;
- reproduce analyses without depending on the W&B interface.

---

## Safety

This project follows a few important principles.

### Never store API keys in the repository

Do not add:

```text
WANDB_API_KEY
```

directly to scripts or version-controlled files.

Use:

```bash
wandb login
```

or environment variables instead.

Files containing credentials should always be excluded through:

```text
.gitignore
```

---

### Keep backup and deletion separate

Scripts responsible for downloading data **must not automatically remove data**.

This substantially reduces the risk of accidental data loss.

---

### Always use a dry run before deletion

Any future cleanup tool should provide a mode such as:

```bash
--dry-run
```

that shows exactly what would be removed without performing any deletion.

---

## Requirements

The project will primarily use Python and the W&B Public API.

Expected dependencies include:

```text
wandb
pandas
pyarrow
tqdm
```

The definitive dependency list will be maintained in:

```text
requirements.txt
```

---

## Setup

Install the dependencies:

```bash
pip install -r requirements.txt
```

Log in to W&B:

```bash
wandb login
```

Check the authenticated account:

```bash
wandb status
```

---

## Repository structure

Proposed initial structure:

```text
wandb-project-archiver/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── config/
│   └── example_config.yaml
│
├── scripts/
│   ├── inventory.py
│   ├── backup_runs.py
│   ├── backup_artifacts.py
│   ├── verify_backup.py
│   └── cleanup.py
│
├── src/
│   └── wandb_archiver/
│
└── reports/
```

Directories containing actual backups **must not be committed to Git**.

For example:

```gitignore
wandb_archive/
*.parquet
```

Large files should instead be stored on local disks, servers, or other appropriate storage systems.

---

## Roadmap

Development is planned in the following stages:

- [x] Implement project inventory
- [x] Inventory runs and associated files
- [x] Inventory artifacts and artifact versions
- [x] Estimate storage usage
- [ ] Identify the largest storage consumers
- [ ] Export inventory reports to CSV
- [ ] Implement metadata/config/summary backup
- [ ] Implement metric history backup
- [ ] Implement run file downloads
- [ ] Implement artifact downloads
- [ ] Support resuming interrupted downloads
- [ ] Generate backup manifests
- [ ] Implement backup verification
- [ ] Implement cleanup analysis tools
- [ ] Implement `--dry-run` mode
- [ ] Implement controlled W&B cleanup

---

## General principle

The goal is not simply to copy the contents of W&B.

The objective is to transform experiment data into a **structured, verifiable, and reusable local archive**, allowing W&B storage costs to be reduced without compromising future analyses or experiment reproducibility.

**Main rule:**

> Data should only be removed from W&B after the corresponding backup has been downloaded, verified, and reviewed.
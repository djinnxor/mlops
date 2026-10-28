# mlops — User Guide

A small tool for **writing down your ML work as you do it**: what you tried, what data you used, what you measured, and what each step grew out of.

It is not a training framework and it does not store your models or datasets. It stores *references* and *reasoning* — one JSON file per project, plus a web dashboard that draws your work as a tree. Everything is Python standard library, so there is nothing to install besides the package itself and nothing to run in the background.

Use it when you want to be able to answer, three weeks later: *which dataset did that 0.78 come from, and what did I change to get it?*

---

## Contents

 1. [Install](#1-install)
 2. [Choose one docs folder](#2-choose-one-docs-folder)
 3. [The one idea you need](#3-the-one-idea-you-need)
 4. [Your first project](#4-your-first-project)
 5. [Open the dashboard](#5-open-the-dashboard)
 6. [Working by clicking](#6-working-by-clicking)
 7. [Everyday recipes](#7-everyday-recipes)
 8. [Benchmark tables](#8-benchmark-tables)
 9. [Importing a Weights & Biases run](#9-importing-a-weights--biases-run)
10. [Field reference](#10-field-reference)
11. [Your file is safe](#11-your-file-is-safe)
12. [Troubleshooting](#12-troubleshooting)
13. [Cheat sheet](#13-cheat-sheet)

---

## 1. Install

Requires **Python 3.10 or newer**. Nothing else — the package is pure standard library, so there is no dependency to resolve and no compiler involved.

Pick the route that matches what you were handed:

| You were given | Route |
| --- | --- |
| a `.whl` file | [A — the wheel](#a-from-a-wheel-file) |
| a repository URL | [B — pip from the URL](#b-straight-from-the-repository-url) |
| a readable path on this machine | [C — no install at all](#c-no-install-at-all) |
| just a dashboard link | nothing to install — skip to [section 5](#5-open-the-dashboard) |
| and you want to change the tool itself | [D — editable clone](#d-editable-clone) |

Routes A, B and C need no `git clone` and leave the original copy where it is.

### A. From a wheel file

The entire package is one \~65 KB file, valid for any OS and any Python 3.10+ (`mlops-0.1.0-py3-none-any.whl`). Into a project virtualenv:

```bash
cd ~/path/to/your-ml-repo
python3 -m venv .venv                    # only if it has none yet
.venv/bin/pip install ~/Downloads/mlops-0.1.0-py3-none-any.whl
```

Or for your user's Python everywhere — Debian and Ubuntu mark the system Python as externally managed (PEP 668), so plain `pip install` is refused. Installing into your user site touches nothing system-wide, since the package has no dependencies:

```bash
pip install --user --break-system-packages ~/Downloads/mlops-0.1.0-py3-none-any.whl
```

This needs no repository access at all — the file can arrive by email, chat or USB stick. To update, re-install a newer wheel with `--force-reinstall`.

### B. Straight from the repository URL

pip does the fetching, so you never run `git clone` yourself and no checkout is left behind:

```bash
pip install --user --break-system-packages "git+https://github.com/minje1112/mlops.git"
```

Needs `git` on your `PATH` and read access to the repository. Update later with `pip install --upgrade --force-reinstall "git+https://github.com/minje1112/mlops.git"`.

### C. No install at all

If the source folder is already on this machine and you can read it, just point Python at it. Nothing is copied, built, or written anywhere:

```bash
export PYTHONPATH=/path/to/mlops          # the folder containing pyproject.toml
python3 -c "import mlops; print(mlops.__file__)"
python3 -m mlops.web
```

Add the `export` line to your `~/.bashrc` to make it permanent. The only difference from a real install is that the `mlops-web` command does not exist — `python3 -m mlops.web` is the identical program.

> **If the folder lives in someone else's home directory**, this route usually fails for permission reasons rather than Python ones: Ubuntu creates home directories as mode `750`, so a second account on the same machine cannot even traverse `/home/<someone-else>`. Either the owner grants traversal (`chmod o+x /home/<owner>`), or the folder is placed somewhere shared such as `/opt/mlops` or `/srv/mlops`, or you use route A instead.

### D. Editable clone

Only worth it if you intend to modify the tool:

```bash
git clone https://github.com/minje1112/mlops.git ~/tools/mlops
pip install --user --break-system-packages -e ~/tools/mlops
```

`-e` (editable) links rather than copies, so a later `git pull` updates every project at once. It needs **write** access to the clone, because the build step writes an `.egg-info` folder into it — which is why you cannot use `-e` against a read-only copy belonging to someone else.

### Check it worked

```bash
python3 -c "import mlops; print(mlops.__file__)"
mlops-web --help          # or: python3 -m mlops.web --help
```

If `mlops-web` is not found after route A, B or D, then `~/.local/bin` is missing from your `PATH`. Either add it, or use `python3 -m mlops.web` — the two are the same program.

### Handing it to someone else

To produce the wheel from route A, run this in the source folder and send the resulting file:

```bash
pip wheel --no-deps --wheel-dir dist .
# -> dist/mlops-0.1.0-py3-none-any.whl
```

The dashboard HTML is bundled inside the wheel, so the recipient needs nothing but the one file. Alternatively, keep the code to yourself entirely and share only your running dashboard — see the warning in [section 5](#5-open-the-dashboard)before you do, because it grants write access to your documents.

## 2. Choose one docs folder

Every project is one JSON file. `save()` writes into:

1. the `root=` argument, if you pass one;
2. otherwise `$MLOPS_DOCS`, if it is set;
3. otherwise `./mlops_docs`, relative to wherever the script ran.

Option 3 means each repository gets its own pile of documents and its own dashboard. That is usually not what you want. Set one shared folder once:

```bash
echo 'export MLOPS_DOCS="$HOME/mlops_docs"' >> ~/.bashrc && source ~/.bashrc
```

Now any script in any repository saves into the same place, and one dashboard shows all of it.

> Back this folder up, or keep it in a private git repo. It is the only copy of your record.

**Two people sharing one folder.** It works, but give the *directory* group write permission, not just the files inside it. Saving writes a temporary file beside the document and moves it into place, which is a directory operation — so a collaborator with write access to the JSON but not to the folder holding it cannot save. The same goes for the `.locks/`, `.history/` and `attachments/` subfolders:

```bash
chgrp -R ml-team ~/mlops_docs && chmod -R g+ws ~/mlops_docs
```

Give each person their own folder instead if they are tracking unrelated work — the dashboard only ever reads one folder at a time.

---

## 3. The one idea you need

A project is a **tree of nodes**. Each node is one piece of work, and it names the node(s) it grew out of. There are five kinds:

| Node | Id | What it is for |
| --- | --- | --- |
| **action** | `act-001` | something you did — kickoff, a refactor, a decision |
| **note** | `note-001` | something you observed — a hypothesis, a failure mode |
| **dataset** | `ds-001` | a versioned pointer to data (a path or URL, never the data) |
| **experiment** | `exp-001` | an evaluation, training or fine-tune run, with params and metrics |
| **artifact** | `art-001` | an output — model, export, report, deployment |

Three rules govern the shape:

- **The first node you create is the root.** It has no parents.
- **Every node after that needs at least one parent.** Nothing floats.
- **A node may have any number of parents and children.** A fine-tune that used a baseline run *and* two datasets records all three.

That is the whole model. The payoff is lineage: select any node in the dashboard and its entire origin chain lights up.

Two conveniences worth knowing up front:

- Omit `parents=` and the node attaches to the root. Fine for short scripts; pass it explicitly when you care about the real origin.
- Passing `parents=[]` is **refused** — an empty list means "no origin", which the rules do not allow.

---

## 4. Your first project

Save this as `track.py` and run it. It is a complete, realistic story: scope the work, register the data, measure a baseline, write down what you noticed, then train something better.

```python
from mlops import MLOpsWriter

writer = MLOpsWriter("churn-model", objective="beat 0.80 PR-AUC")

# 1. The root: what you did first.
kickoff = writer.add_action("kickoff", "scope the churn model", category="planning")

# 2. The data. A reference only — nothing is copied.
events = writer.add_dataset("churn-events",
                            "s3://acme/churn/2026-10/events.parquet",
                            split="train", parents=kickoff["id"])

# 3. A baseline you already have numbers for.
base = writer.add_experiment("logreg-baseline",
                             parents=[kickoff["id"], events["id"]],
                             mode="evaluation",
                             metrics={"pr_auc": 0.71})

# 4. What you saw. Notes hang off the work that prompted them.
note = writer.add_note("recent signups dominate the errors",
                       "most false negatives have tenure < 30 days",
                       parents=base["id"])

# 5. A run tracked live: timing, status and environment are captured for you.
with writer.run("lightgbm",
                parents=[base["id"], note["id"]],
                datasets={"churn-events": "train"},
                mode="training",
                architecture="gbdt, 64 leaves") as run:
    run.log_params(learning_rate=0.05, num_leaves=64)
    run.log_metrics(pr_auc=0.78)
    run.log_artifact("churn-lgbm", "s3://acme/churn/models/lgbm-v1.txt")

writer.set_draft("next: try class weights on the <30d cohort")
writer.save()
```

```
$ python3 track.py
```

That writes `$MLOPS_DOCS/churn-model.json` and prints nothing. The tree it built:

```
act-001  kickoff
└── ds-001   churn-events (v1, train)
    └── exp-001  logreg-baseline — evaluation / completed
        └── note-001  recent signups dominate the errors
            └── exp-002  lightgbm — training / completed
                └── art-001  churn-lgbm
```

**What** `writer.run(...)` **did for free:** assigned `exp-002`, timed the block, recorded the Python version, platform and current git commit, and set the status to `completed`. Had the block raised, the run would be stored as `failed` with the exception message — and the exception still propagates, so your script behaves normally. Failed experiments are documented too, which is the point.

---

## 5. Open the dashboard

```bash
mlops-web
```

```
mlops dashboard: http://127.0.0.1:8787
reading projects from: /home/you/mlops_docs
```

Open that URL. Options:

| Flag | Meaning |
| --- | --- |
| `--root PATH` | read a different docs folder (overrides `$MLOPS_DOCS`) |
| `--port N` | default `8787`; `--port 0` picks any free port |
| `--host H` | default `127.0.0.1` (this machine only) |
| `--no-open` | disable opening folders in your desktop file manager |

The page is re-read from disk on every request, so you can leave the server running while scripts save — just refresh.

> `--host 0.0.0.0` **exposes the dashboard on your network, and the dashboard can write to your documents.** There is no authentication. Only do that on a network you trust.

---

## 6. Working by clicking

You never have to write Python. Everything above can be done in the browser.

**Left column** lists your projects, most recently active first, with a filter box and **+ New** to create one. A brand-new project asks you to **Create the root action** first, because of the root rule.

**Centre** draws the tree, top-down. Click any node to select it: its whole ancestry lights up, everything unrelated dims, and a panel opens on the right with its fields, notes, attachments, parents and children. From that panel:

- **Add below** — create a child with this node pre-filled as the parent. Ctrl/Cmd-click in the parent list to pick several (a fine-tune often has three).
- **Edit** — revise any field and stamp the node's last-edited time.
- **Attach** — add a picture, PDF, link or folder.
- **Delete** — remove the node; its children are re-attached to its parents, so removing something from the middle of a chain closes the gap instead of orphaning everything below. An **Undo** appears straight after.

**Below the tree** are flat views of the same nodes: a metric summary, the experiments table, dataset versions with their splits, and artifacts. Tick two or more rows in the experiments table to **compare** them — the comparison shows only the parameters that actually *differ*, and marks which run won each metric, in the right direction for that metric (lower wins for `cer`, `loss`, `latency`).

**The sticky note** beside the root is the project's side note (see below). A dot on it means there is something inside.

Anything you change in the browser is written to the same JSON file, so `load_project()` returns exactly what you see.

---

## 7. Everyday recipes

### Resume a project later

```python
from mlops import load_project

writer = load_project("churn-model")       # the slug = the JSON filename stem
```

Loading remembers where the project came from, so **finished runs autosave from then on**. Pass `autosave=False` to `run(...)` to opt out of one, or `autosave=True` to force it on a project that has never been saved.

### Track a run

```python
with writer.run("lightgbm", parents=["exp-001"],
                datasets={"churn-events": "train", "churn-holdout": "test"},
                mode="finetune", architecture="LoRA r=16") as run:
    run.log_params(learning_rate=1e-4, rank=16)   # keywords …
    run.log_params({"optimizer": "adamw"})        # … or a dict
    run.set_architecture("LoRA r=32")             # revise mid-run
    run.log_metrics(pr_auc=0.81)                  # merged, so call it repeatedly
    run.log_evaluation(y_true, y_pred)            # accuracy/precision/recall/f1
    run.log_artifact("churn-lora", "s3://acme/churn/adapters/v1")
```

- `datasets={name: role}` names the data the run used and what each one was for. Every key must be an **already registered** dataset name (or a node id) — the dataset becomes a parent of the run automatically. `dataset="churn-events"` is shorthand for one dataset with the role `train`.
- `log_evaluation(y_true, y_pred)` derives the four classification metrics for you: binary by default, macro-averaged for multiclass. Use `prefix="val_"` to namespace them. (Available standalone as `from mlops import evaluate`.)
- `mode=` must be `evaluation`, `training` or `finetune`.

Already have the numbers and don't need timing? Use `add_experiment(...)`instead, as in the tutorial.

### Add numbers to a run that already finished

Scored a checkpoint the next day? Re-open the run — `log_into` returns the same handle, with the same merge semantics, so new numbers *add* to what is there:

```python
run = writer.log_into("exp-002")
run.log_metrics(holdout_pr_auc=0.76)
run.log_artifact("churn-lgbm-v2", "/models/lgbm-v2.txt")
writer.save()
```

Use `writer.edit_node("exp-002", metrics={...})` when you mean to **replace** the field outright — that is what the dashboard's Edit button does.

### Compare runs in Python

```python
result = writer.compare(["exp-001", "exp-002"])
result["differing"]    # only the parameters that actually differ
result["metrics"]      # each metric, with "best" naming the winning run
```

Takes at least two experiments.

### Version a dataset

Every `add_dataset` call under the same name creates the **next version**, and the previous version automatically becomes its parent — so a dataset's history is part of the tree:

```python
writer.add_dataset("churn-events", "s3://acme/churn/v1.parquet", split="train")
writer.add_dataset("churn-events", "s3://acme/churn/v2.parquet")   # v2, parented to v1

writer.latest_dataset("churn-events")     # the newest version node
writer.dataset_history("churn-events")    # every version, oldest first
writer.log_dataset_change("churn-events", "filter", "dropped bot sessions")
```

`set_dataset(name, ref)` is the idempotent variant: it creates a new version only when the reference actually changed, and otherwise edits the current one. Handy in a pipeline that re-runs.

A reference may be an absolute or relative filesystem path, or a URL using `http(s)://`, `s3://`, `gs://` or `file://`. Splits: `raw`, `train`, `validation`, `test`, `features`, `other`.

### Attach pictures, PDFs, links and folders

```python
writer.attach_file(node, "plots/confusion.png", "confusion matrix")
writer.attach_link(node, "https://example.org/model-card", "model card")
writer.attach_path(node, "~/datasets/churn/exported")
writer.remove_attachment(node, "att-001")
```

`attach_file` **copies** the file into `<docs folder>/attachments/<project>/<node>/`, so it survives the original being moved or deleted (limit 32 MB each). Images and PDFs preview in the dashboard. `attach_path` leaves the folder where it is and just records it.

Any filesystem path written into a node's notes — plus every `path` attachment — becomes a clickable 📁 chip in the dashboard. Clicking it opens that folder in your desktop file manager. Because that launches a desktop program, it is only offered when the server is bound to localhost, and `mlops-web --no-open` turns it off entirely.

### The side note

Every project has one free-text scratchpad that is deliberately **not** a node: the thinking that has no place in the graph yet, a pasted metric block, a reminder for next time.

```python
writer.set_draft("mixed30 beat textonly.\n\nnext: try r=64")
writer.draft, writer.draft_updated_at
writer.set_draft("")          # clearing it also drops the timestamp
```

It travels with the document and reaches the markdown export, but never appears in the tree, the counts or the lineage. In the dashboard it is the sticky note beside the root — click it, Ctrl/Cmd+Enter to save.

### Walk the graph

```python
writer.root                       # the origin node
writer.graph()                    # {"nodes": [...], "edges": [...], "depths": {...}}
writer.ancestors("exp-002")       # everything this experiment grew out of
writer.children("act-001")        # what came next
writer.experiments                # or .dataset_versions / .artifact_nodes
                                  #    / .action_nodes / .note_nodes
writer.get_node("note-001")["updated_at"]
```

Re-parenting is checked against a node's descendants, so the graph can never form a cycle:

```python
writer.edit_node("exp-002", parents=["exp-001", "ds-002"])   # re-home it
```

### Chain artifacts

A model can lead to an export and then to a deployment:

```python
writer.add_artifact("model.onnx", "s3://acme/models/m.onnx",
                    kind="export", derived_from="churn-lgbm")
writer.add_artifact("scorer", "https://scoring.internal/churn",
                    kind="deployment", derived_from="model.onnx")
```

Kinds are `model`, `export`, `report`, `deployment`. Registering an artifact under an existing name **updates it in place** rather than adding a duplicate.

### Export to Markdown

```python
writer.to_markdown("churn-model.md")
```

Writes the tree, every node's fields, attachments, lineage edges and the side note as one readable document — useful for a PR description or a hand-off.

### Edit safely from a script while the dashboard is open

```python
from mlops.store import edit_project

with edit_project("churn-model") as writer:    # locked for the whole block
    writer.add_action("retrain", "weekly refresh", parents="exp-002")
```

See [section 11](#11-your-file-is-safe) for why this matters.

---

## 8. Benchmark tables

A benchmark scores several models on the same criteria. That is a table, not a tree, so it lives beside the graph rather than in it.

Hand the dashboard the JSON your evaluation script produced and it becomes a comparison table: one row per model, one column per metric, the winner of each metric marked, and a bar showing where every model sits within that metric's range.

Nothing in the tracker knows what your metrics mean — **the report declares them**, so a different project with a different benchmark drops in unchanged:

```json
{
  "schema": "doctag-eval/1",
  "labels": "labels/holdout.jsonl",
  "page_count": 4,
  "metrics": {
    "structure": { "tag_accuracy": { "label": "tag accuracy", "higher_is_better": true } },
    "reading":   { "cer":          { "label": "character error rate", "higher_is_better": false } }
  },
  "models": {
    "base": { "structure": { "tag_accuracy": 0.1089 }, "reading": { "cer": 0.1059 } },
    "002":  { "structure": { "tag_accuracy": 0.2782 }, "reading": { "cer": 0.0969 } }
  }
}
```

Grouping is optional — a flat `"metrics": {"pr_auc": {...}}` works too, and so do flat model scores. `higher_is_better` is optional as well; left out, the direction is inferred from the metric's name. Anything else at the top level (a labels file, a page count) is kept and shown as metadata.

```python
writer.add_evaluation("eval/holdout.json", name="holdout bench")
writer.evaluation_table("eval-001")      # winners and bar positions worked out
writer.set_evaluation_value("eval-001", "002", "reading.cer", 0.0931)
writer.add_evaluation_model("eval-001", "003", scores={"reading.cer": 0.088})
writer.add_evaluation_metric("eval-001", "latency_ms", higher_is_better=False)
```

Each model key is matched to the experiment node that produced it, by node id or by the digits in it (`"002"` → `exp-002`), falling back to node titles only for distinctive keys. A generic key like `"base"` is left unlinked for you to set by hand, because a wrong link silently misattributes results.

In the dashboard: **Import report** reads a report file, clicking any cell types a value into it, and **Add model** / **Add metric** extend the table — so a result measured later, or a criterion added later, goes in without re-running anything. Re-importing a report under the same name refreshes the numbers while keeping the links you made by hand.

---

## 9. Importing a Weights & Biases run

A run that crashed records only the exception, while W&B still holds every metric logged before it died. Pull one into a node:

```bash
# from the local run directory — no network, no wandb package needed
python3 -m mlops.integrations.wandb wandb/run-20260902_111641-niqajvlo \
    --project churn-model --parents ds-001

# or through the API (needs the wandb package installed). entity/project/run_id,
# the run URL, and the path copied out of the address bar all work:
python3 -m mlops.integrations.wandb my-team/Churn-Restart/19hgozfy \
    --project churn-model --parents ds-003,exp-003
```

| Flag | Meaning |
| --- | --- |
| `--project` | the mlops project slug to import into (required) |
| `--parents` | comma-separated parent node ids (required) |
| `--mode` | `evaluation` |
| `--title` | node title, if not the run's name |
| `--root` | docs folder, if not `$MLOPS_DOCS` |
| `--include-config` | record the run's full config, not just its command line |
| `--keep-throughput` | keep `*_samples_per_second`, `total_flos` and friends |

Or from Python:

```python
from mlops import load_project
from mlops.integrations.wandb import import_run

writer = load_project("churn-model")
import_run(writer, "wandb/run-20260902_111641-niqajvlo", parents="ds-001")
writer.save()
```

**What comes across:** the run's command line as parameters, its summary as metrics, runtime as duration, Python / OS / GPU / CUDA / git commit as environment, and the run URL as a link when the source knows it.

Notes worth knowing:

- The **entity is whoever owns the run** — for a team run that is the team, not your username. Copy it from the run's URL rather than assuming it is your login.
- A run only has a local directory on the machine that produced it. Point at a `wandb/run-*` path that does not exist and the importer says so, rather than reading your filesystem path as a W&B run path.
- **Re-importing the same run updates its node** rather than adding a second one, so a run can be pulled again once it finishes.
- A local directory has no authoritative final state, so the importer only claims `failed` when the console log ends in an exception, and otherwise leaves the status alone. A status your training script recorded first-hand is never overwritten by a guess.
- Throughput counters the Trainer logs beside real results are dropped by default, since a "best `total_flos`" across runs means nothing.

---

## 10. Field reference

**Allowed values**

| Setting | Values |
| --- | --- |
| node type | `action`, `note`, `dataset`, `experiment`, `artifact` |
| experiment mode | `evaluation`, `training`, `finetune` |
| experiment status | `running`, `completed`, `failed` |
| dataset split | `raw`, `train`, `validation`, `test`, `features`, `other` |
| artifact kind | `model`, `export`, `report`, `deployment` |
| attachment type | `image`, `pdf`, `file`, `link`, `path` |

**Every node carries**

`id`, `type`, `title`, `summary`, `parents`, `created_at`, `updated_at`, `attachments`, and a `data` dict whose contents depend on the type — for an experiment: `mode`, `model_name`, `architecture`, `parameters`, `metrics`, `status`, `duration_seconds`, `environment`, `error`, `dataset_roles`.

**Where things live**

```
$MLOPS_DOCS/
├── churn-model.json          # one project, one file
├── attachments/<project>/<node>/…
├── .history/<project>/…      # last 25 versions, for undo
├── .trash/                   # deleted projects
└── .locks/                   # one lock file per project
```

---

## 11. Your file is safe

The project JSON is the only copy of your record, so writing it is deliberate.

**Every save is atomic.** The new document is written to a temporary file in the *same directory*, flushed to disk, and only then moved over the original with `os.replace`. A crash, a `kill -9` or a full disk part-way through leaves the previous document untouched instead of a half-written one. A reader always sees one complete version or the other, never a torn mix.

**Writers take a lock.** A training script autosaving while you edit in the dashboard would otherwise be two processes each loading, changing and writing back the whole file — whichever finished second would silently erase the other's change. Every save holds an exclusive `flock` for the entire load-change-write cycle. If you do your own read-modify-write from a script, wrap it in `edit_project()` so your whole block is covered, not just the save.

**Every save keeps the previous version.** The last 25 live under `.history/<project>/`, so any change can be reverted — and undo is itself undoable:

```python
from mlops.store import undo_project, history
undo_project("churn-model")
history("churn-model")
```

**Deleting moves things aside rather than destroying them.**

```python
from mlops.store import delete_project, trashed_projects, restore_project
delete_project("churn-model")      # → .trash/
restore_project("churn-model")
```

Deleting a *node* re-attaches its children to its parents, so removing something from the middle of a chain closes the gap.

**Newer documents are refused, not mangled.** Each document records the format it was written in (`"schema_version": 3`). Opening a document written by a *newer*version of the package would silently drop the fields today's code does not know about — and the next save would write that truncated document back over the original. So loading it fails with a message telling you to upgrade instead. Older documents are upgraded in memory on load, so old files keep working; the file on disk is rewritten in the current form the next time you save.

---

## 12. Troubleshooting

`every node after the root needs at least one parent — name the node(s) this work grew out of`You passed `parents=[]`. Omit the argument entirely to attach to the root, or name real parents.

`the first node in a project is the root and cannot have parents`The project is empty and you gave the first node a parent. Create the root first.

`KeyError: project 'x' not found in /path`Wrong slug or wrong folder. The slug is the JSON filename without `.json` — run `python3 -c "from mlops import list_projects; print([p['project_name'] for p in list_projects()])"`, and check `echo $MLOPS_DOCS`.

`FileExistsError: project 'x' already existscreate_project` refuses to overwrite. Use `load_project("x")` to continue it.

`KeyError: dataset 'train' not founddataset=` / `datasets={...}` take a registered dataset **name** or node id, not a split name. Call `add_dataset(...)` first.

`dataset reference must use a supported URL/URI scheme`Use a filesystem path or a `http(s)://`, `s3://`, `gs://` or `file://` URL.

`experiment mode must be one of evaluation, training, finetune`Those three only. See [section 10](#10-field-reference) for every enum.

`'exp-003' descends from 'exp-001', so it cannot become its parent`Re-parenting would create a cycle.

`comparing takes at least two experiments` — tick two rows, not one.

`edit_node needs at least one field to change` — pass a field.

`TimeoutError: another process has been writing project 'x' for over 15s`Another process holds the lock. Usually a hung script; check for stray `python3`processes writing that project.

`was written by a newer version of mlops (schema 4, this package understands 3)git pull` in the mlops repo. With an editable install that is all it takes.

`cannot bind 127.0.0.1:8787` — something else is on the port. Use `mlops-web --port 0` to pick a free one.

**The dashboard shows a banner telling me to restart the server.** The page is newer than the running process. Stop `mlops-web` and start it again.

**The dashboard lists no projects.** It reads the folder printed on startup — check that line against `echo $MLOPS_DOCS`, or point it explicitly with `mlops-web --root ~/mlops_docs`.

**📁 chips do nothing.** Opening a folder launches a desktop program, so it is only offered when the server is bound to localhost and `--no-open` was not used.

**`ModuleNotFoundError: No module named 'mlops'`** Either nothing is installed in the interpreter you are running, or you are on route C and `PYTHONPATH` is not set in this shell. Check which interpreter you got with `python3 -c "import sys; print(sys.executable)"` — a common cause is installing into your user site while running a project virtualenv, which does not see it.

**`Permission denied` reading the source folder even though `PYTHONPATH` is right.** The folder sits in another account's home directory. See the warning under [route C](#c-no-install-at-all).

**`PermissionError` saving into a shared docs folder.** You need write permission on the *directory*, not only on the JSON file. See [section 2](#2-choose-one-docs-folder).

**`pip install -e` fails writing `.egg-info` into the source folder.** An editable install needs write access to the code, so it cannot be used against a read-only copy belonging to someone else. Use a wheel ([route A](#a-from-a-wheel-file)) instead.

`pip install` **says the environment is externally managed.** See [section 1](#1-install) — use `--user --break-system-packages`, or a venv.

---

## 13. Cheat sheet

```python
from mlops import MLOpsWriter, load_project, list_projects, evaluate

# start / resume
writer = MLOpsWriter("name", objective="...")
writer = load_project("name")

# build the tree
writer.add_action("title", "details", category="planning", parents=...)
writer.add_note("title", "details", parents=...)
writer.add_dataset("name", "s3://…", split="train", parents=...)
writer.add_experiment("model", mode="evaluation", metrics={...}, parents=...)
writer.add_artifact("name", "ref", kind="model", derived_from="…")

# track a run
with writer.run("model", datasets={"ds": "train"}, mode="training") as run:
    run.log_params(lr=0.05); run.log_metrics(pr_auc=0.78)
    run.log_evaluation(y_true, y_pred); run.log_artifact("name", "ref")

# revise
writer.edit_node("exp-001", summary="…", parents=[...], metrics={...})
writer.log_into("exp-001").log_metrics(holdout=0.76)   # merge, don't replace
writer.delete_node("note-002")

# read
writer.root; writer.graph(); writer.experiments
writer.ancestors("exp-002"); writer.children("act-001")
writer.compare(["exp-001", "exp-002"])

# benchmark tables, side note, export
writer.add_evaluation("bench.json", name="holdout"); writer.evaluation_table("eval-001")
writer.set_draft("…")
writer.to_markdown("report.md")

writer.save()
```

```bash
mlops-web                                  # dashboard at :8787
mlops-web --root ~/mlops_docs --port 0
python3 -m mlops.integrations.wandb <run> --project <slug> --parents <ids>
```

Full design rationale and the reasoning behind each decision is in [README.md](README.md).
# mlops

A personal ML research tracker: projects are trees of nodes (action, note,
dataset, experiment, artifact) saved as JSON, with a local web dashboard.
User docs are in `GUIDE.md`; design reasoning is in `README.md`.

## Answering questions about the research

The records are not in this repository. They are in the folder `$MLOPS_DOCS`, or
`./mlops_docs` when that is unset. If neither exists, say so instead of guessing.

- Read with the Python API: `list_projects()`, then `load_project("slug")` and
  `.nodes`, `.experiments`, `.compare([...])`, `.ancestors(id)`, `.evaluations`.
- Cite node ids (`exp-003`) so the user can find them in the dashboard.
- Write only when asked, and only through the API, never by editing the JSON:

  ```python
  from mlops.store import edit_project
  with edit_project("slug") as writer:
      writer.add_note("title", "details", parents="exp-003")
  ```
- `MLOpsWriter("name")` starts a new document and replaces an existing one of that
  name. To continue a project, use `load_project` or `edit_project`.

## Commands

```bash
python3 -m mlops.web                 # dashboard at http://127.0.0.1:8787
python3 -m pytest -q                 # tests; pytest is the only dev dependency
```

## Code map

- `writer.py`: `MLOpsWriter`, the document and every change to it
- `nodes.py`: graph rules (one root, no cycles, everything else has a parent)
- `store.py`: files, meaning atomic saves, locks, history, trash, attachments
- `merge.py`: three-way merge, used when the file changed since it was loaded
- `evaluations.py`: benchmark reports; `metrics.py` and `utils.py`: scoring
- `web.py`: server and JSON API; `static/dashboard.html`: the dashboard page
- `research.py`: checks and loads the research map; `static/research.html`: its page
  at `/research`. The data is `$MLOPS_DOCS/research/smolvla-camera.json`: every
  link needs `src`, the table or section of the paper it comes from
- `integrations/wandb.py`: Weights & Biases import

## Rules

- Standard library only, Python 3.10+. No CDN or build step in the front end.
- Save through `save_project`/`edit_project`; anything else skips lock and history.
- New page: a file in `static/` plus an entry in `PAGES` in `web.py`; its data goes
  in `DATA_ROUTES`. Raise `API_VERSION` and `NEEDS_API` together when routes change.
- Changing the saved format means raising `SCHEMA_VERSION` and upgrading old
  documents in `MLOpsWriter.from_dict`.
- Escape everything put into HTML with `esc()`.
- A bug fix comes with a test that fails without it.

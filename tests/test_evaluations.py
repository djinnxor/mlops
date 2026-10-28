"""Benchmark reports: any project's metrics, not just one benchmark's."""
import json

import pytest

from mlops import MLOpsWriter
from mlops.evaluations import link_models, normalise, table

GROUPED = {
    "schema": "doctag-eval/1",
    "generated_at": "2026-09-25T08:06:57+00:00",
    "labels": "labels/zaavar_labels.jsonl",
    "page_count": 4,
    "metrics": {
        "structure": {
            "tag_accuracy": {"label": "tag accuracy", "higher_is_better": True},
            "tree_edit_distance": {"label": "tree edit distance", "higher_is_better": False},
        },
        "reading": {"cer": {"label": "character error rate", "higher_is_better": False}},
    },
    "models": {
        "base": {"predictions": "output/base.json", "pages_missing": [],
                 "structure": {"tag_accuracy": 0.1089, "tree_edit_distance": 0.4101},
                 "reading": {"cer": 0.1059}},
        "002": {"predictions": "output/002.json", "pages_missing": [],
                "structure": {"tag_accuracy": 0.2782, "tree_edit_distance": 0.3003},
                "reading": {"cer": 0.0969}},
        "005": {"predictions": "output/005.json", "pages_missing": [],
                "structure": {"tag_accuracy": 0.4693, "tree_edit_distance": 0.2397},
                "reading": {"cer": 0.7565}},
    },
}

# A different project's benchmark: no groups, flat scores, one metric undeclared.
FLAT = {
    "schema": "retrieval-bench/2",
    "metrics": {
        "ndcg_at_10": {"label": "nDCG@10", "higher_is_better": True},
        "latency_ms": {},
    },
    "models": {"bm25": {"ndcg_at_10": 0.41, "latency_ms": 12.0},
               "dense": {"ndcg_at_10": 0.58, "latency_ms": 91.0}},
}


@pytest.fixture
def project():
    writer = MLOpsWriter(project_name="granite")
    root = writer.add_action("kickoff", "scope it")
    writer.add_dataset("train", "/data/train", parents=root["id"])
    for _ in range(5):
        writer.add_experiment("granite", dataset="train", mode="finetune")
    return writer


# ------------------------------------------------------------------- reading

def test_a_grouped_report_is_read_with_its_own_metrics():
    report = normalise(GROUPED, name="zaavar")
    assert [(c["group"], c["key"]) for c in report["columns"]] == [
        ("structure", "tag_accuracy"), ("structure", "tree_edit_distance"), ("reading", "cer")]
    assert report["columns"][0]["label"] == "tag accuracy"
    assert report["columns"][1]["higher_is_better"] is False
    # anything the report carried beyond metrics and models is kept
    assert report["meta"] == {"labels": "labels/zaavar_labels.jsonl", "page_count": 4}
    base = next(r for r in report["rows"] if r["key"] == "base")
    assert base["scores"] == {"structure.tag_accuracy": 0.1089,
                              "structure.tree_edit_distance": 0.4101, "reading.cer": 0.1059}
    assert base["meta"]["predictions"] == "output/base.json"


def test_a_flat_report_from_a_different_benchmark_works_unchanged():
    report = normalise(FLAT)
    assert [c["key"] for c in report["columns"]] == ["ndcg_at_10", "latency_ms"]
    assert all(c["group"] == "" for c in report["columns"])
    # direction was declared for one metric and inferred from the name for the other
    assert report["columns"][0]["higher_is_better"] is True
    assert report["columns"][1]["higher_is_better"] is False      # latency: lower is better
    assert report["rows"][0]["scores"] == {"ndcg_at_10": 0.41, "latency_ms": 12.0}


def test_a_report_must_declare_metrics_and_models():
    with pytest.raises(ValueError, match="no metrics"):
        normalise({"models": {"a": {}}})
    with pytest.raises(ValueError, match="no models"):
        normalise({"metrics": {"cer": {}}})
    with pytest.raises(ValueError, match="JSON object"):
        normalise([])


# --------------------------------------------------------------- comparison

def test_the_table_picks_a_winner_per_metric_in_its_own_direction():
    view = table(normalise(GROUPED))
    winners = {}
    for row in view["rows"]:
        for cell in row["cells"]:
            if cell["best"]:
                winners[cell["slot"]] = row["key"]
    assert winners == {
        "structure.tag_accuracy": "005",        # highest wins
        "structure.tree_edit_distance": "005",  # lowest wins
        "reading.cer": "002",                   # lowest wins
    }
    assert next(r for r in view["rows"] if r["key"] == "005")["wins"] == 2


def test_the_bar_position_follows_the_metric_direction():
    view = table(normalise(GROUPED))
    by_key = {row["key"]: row for row in view["rows"]}
    cer = next(i for i, c in enumerate(view["columns"]) if c["key"] == "cer")
    # 002 has the lowest cer, so it sits at the good end even though it is smallest
    assert by_key["002"]["cells"][cer]["share"] == 1.0
    assert by_key["005"]["cells"][cer]["share"] == 0.0


def test_a_missing_score_is_reported_as_missing_not_zero():
    raw = json.loads(json.dumps(GROUPED))
    del raw["models"]["002"]["reading"]["cer"]
    view = table(normalise(raw))
    row = next(r for r in view["rows"] if r["key"] == "002")
    cer = next(c for c in row["cells"] if c["slot"] == "reading.cer")
    assert cer["value"] is None and cer["best"] is False and cer["share"] is None


# ------------------------------------------------------------------ linking

def test_models_link_to_the_experiment_that_produced_them(project):
    report = normalise(GROUPED)
    link_models(report, project.nodes)
    assert {r["key"]: r["node"] for r in report["rows"]} == {
        "base": None, "002": "exp-002", "005": "exp-005"}


def test_a_short_generic_key_never_claims_a_node_by_title(project):
    project.add_experiment("base only model on mixed", dataset="train")
    report = normalise(GROUPED)
    link_models(report, project.nodes)
    # "base" is too generic to match a title — a wrong link is worse than none
    assert next(r for r in report["rows"] if r["key"] == "base")["node"] is None


# ---------------------------------------------------------------- the writer

def test_adding_editing_and_extending_a_report(project):
    report = project.add_evaluation(GROUPED, name="zaavar")
    assert report["id"] == "eval-001"
    assert project.evaluations == [report]

    project.set_evaluation_value("eval-001", "base", "reading.cer", 0.05)
    view = project.evaluation_table("eval-001")
    cer_index = next(i for i, c in enumerate(view["columns"]) if c["key"] == "cer")
    base = next(r for r in view["rows"] if r["key"] == "base")
    assert base["cells"][cer_index]["value"] == 0.05
    assert base["cells"][cer_index]["best"] is True      # now the lowest

    project.add_evaluation_metric("eval-001", "latency_ms", group="speed")
    project.add_evaluation_model("eval-001", "009", node="exp-003")
    project.set_evaluation_value("eval-001", "009", "speed.latency_ms", 42.0)
    view = project.evaluation_table("eval-001")
    assert view["columns"][-1]["key"] == "latency_ms"
    assert view["columns"][-1]["higher_is_better"] is False     # inferred from the name
    assert next(r for r in view["rows"] if r["key"] == "009")["node"] == "exp-003"


def test_reimporting_the_same_report_refreshes_it_and_keeps_manual_links(project):
    project.add_evaluation(GROUPED, name="zaavar")
    project.get_evaluation("eval-001")["rows"][0]["node"] = "exp-004"   # linked by hand

    refreshed = json.loads(json.dumps(GROUPED))
    refreshed["models"]["base"]["structure"]["tag_accuracy"] = 0.9
    project.add_evaluation(refreshed, name="zaavar")

    assert len(project.evaluations) == 1                 # replaced, not stacked
    base = next(r for r in project.get_evaluation("eval-001")["rows"] if r["key"] == "base")
    assert base["scores"]["structure.tag_accuracy"] == 0.9
    assert base["node"] == "exp-004"                     # the hand-made link survived


def test_evaluation_edits_are_validated(project):
    project.add_evaluation(GROUPED, name="zaavar")
    with pytest.raises(KeyError, match="not a metric"):
        project.set_evaluation_value("eval-001", "base", "nope", 1.0)
    with pytest.raises(KeyError, match="not a model"):
        project.set_evaluation_value("eval-001", "nope", "reading.cer", 1.0)
    with pytest.raises(ValueError, match="already in"):
        project.add_evaluation_model("eval-001", "base")
    with pytest.raises(ValueError, match="already a metric"):
        project.add_evaluation_metric("eval-001", "cer", group="reading")
    with pytest.raises(KeyError):
        project.get_evaluation("eval-404")


def test_reports_are_project_data_not_nodes(project, tmp_path):
    from mlops import load_project

    before = len(project.nodes)
    project.add_evaluation(GROUPED, name="zaavar")
    assert len(project.nodes) == before
    assert len(project.graph()["nodes"]) == before

    project.save(tmp_path)
    reloaded = load_project("granite", tmp_path)
    assert len(reloaded.evaluations) == 1
    assert reloaded.evaluation_table("eval-001")["rows"][0]["key"] == "base"


def test_a_document_without_evaluations_still_loads():
    restored = MLOpsWriter.from_dict({"project_name": "old", "schema_version": 2, "nodes": []})
    assert restored.evaluations == []

"""Situations that used to lose data, or leave a project that would not open."""
import http.client
import json
import threading
import time

import pytest

from mlops import MLOpsWriter, create_project, evaluate, load_project
from mlops import store, web
from mlops.integrations.wandb import RunData, argv_to_params, import_run_data
from mlops.opener import _commands
from test_web import call, serve

REPORT = {"metrics": {"f1": {}}, "models": {"001": {"f1": 0.5}, "002": {"f1": 0.5}}}


@pytest.fixture
def writer(tmp_path):
    project = MLOpsWriter("p")
    project.add_action("root")
    project.save(tmp_path)
    return project


@pytest.fixture
def base(writer, tmp_path):
    httpd, url = serve(tmp_path)
    yield url
    httpd.shutdown()
    httpd.server_close()


def titles(root, slug="p"):
    return [node["title"] for node in load_project(slug, root).nodes]


# ------------------------------------------------------------ concurrent edits

def test_a_late_save_keeps_edits_made_meanwhile(writer, tmp_path):
    with store.edit_project("p", tmp_path) as other:
        other.add_note("from the dashboard")
        other.edit_node("act-001", summary="explained")
        other.set_draft("remember this")
    writer.add_experiment("model")
    writer.edit_node("act-001", title="renamed")
    writer.save(tmp_path)

    merged = load_project("p", tmp_path)
    assert titles(tmp_path) == ["renamed", "from the dashboard", "model"]
    assert merged.root["summary"] == "explained"
    assert merged.draft == "remember this"


def test_nodes_created_under_one_id_are_both_kept(writer, tmp_path):
    with store.edit_project("p", tmp_path) as other:
        other.add_experiment("theirs")
    mine = writer.add_experiment("mine")
    picture = tmp_path / "plot.png"
    picture.write_bytes(b"png")
    writer.attach_file(mine, picture)
    child = writer.add_note("about mine", parents=mine["id"])
    writer.save(tmp_path)

    assert mine["id"] == "exp-002" and child["parents"] == ["exp-002"]
    merged = load_project("p", tmp_path)
    assert merged.get_node("exp-001")["title"] == "theirs"
    assert store.attachment_path("p", "exp-002", "plot.png", tmp_path)


def test_a_deletion_elsewhere_sticks_and_reattaches_new_children(writer, tmp_path):
    writer.add_note("middle")
    writer.save(tmp_path)
    with store.edit_project("p", tmp_path) as other:
        other.delete_node("note-001")
    leaf = writer.add_action("leaf", parents="note-001")
    writer.save(tmp_path)
    assert titles(tmp_path) == ["root", "leaf"]
    assert leaf["parents"] == ["act-001"]


def test_two_reparentings_cannot_form_a_loop(writer, tmp_path):
    a, b = writer.add_note("a"), writer.add_note("b")
    writer.save(tmp_path)
    with store.edit_project("p", tmp_path) as other:
        other.edit_node(a["id"], parents=[b["id"]])
    writer.edit_node(b["id"], parents=[a["id"]])
    writer.save(tmp_path)
    merged = load_project("p", tmp_path)
    assert all(n["id"] not in {m["id"] for m in merged.ancestors(n)} for n in merged.nodes)


def test_a_run_is_visible_while_running_and_keeps_edits_made_during_it(writer, tmp_path):
    with writer.run("model") as run:
        assert load_project("p", tmp_path).experiments[0]["data"]["status"] == "running"
        with store.edit_project("p", tmp_path) as other:
            other.edit_node(run.run_id, summary="looks promising")
        run.log_metrics(loss=0.1)
    stored = load_project("p", tmp_path).experiments[0]
    assert (stored["summary"], stored["data"]["status"]) == ("looks promising", "completed")
    assert stored["data"]["metrics"] == {"loss": 0.1}


def test_a_run_deleted_midway_still_records_its_result(writer, tmp_path):
    with writer.run("model") as run:
        with store.edit_project("p", tmp_path) as other:
            other.delete_node(run.run_id)
        writer.save(tmp_path)
        run.log_metrics(loss=0.1)
    assert load_project("p", tmp_path).experiments[0]["data"]["metrics"] == {"loss": 0.1}


def test_the_lock_separates_threads(writer, tmp_path):
    inside, peak = [], []

    def work():
        with store.project_lock("p", tmp_path):
            inside.append(1)
            peak.append(len(inside))
            time.sleep(0.05)
            inside.pop()

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert max(peak) == 1 and store._HELD == {}


# ---------------------------------------------------- undo, trash and identity

def test_history_sorts_in_the_order_it_was_written(writer, tmp_path):
    for index in range(12):
        writer.add_note(f"n{index}")
        writer.save(tmp_path)
    sizes = [len(json.loads(p.read_text())["nodes"]) for p in store.history("p", tmp_path)]
    assert sizes == sorted(sizes) and len(sizes) == 12


def test_saving_without_changes_adds_no_undo_step(writer, tmp_path):
    writer.save(tmp_path)
    assert store.history("p", tmp_path) == []


def test_undo_restores_removed_files(writer, tmp_path):
    source = tmp_path / "a.txt"
    source.write_text("x")
    writer.attach_file("act-001", source)
    writer.save(tmp_path)
    with store.edit_project("p", tmp_path) as other:
        other.remove_attachment("act-001", "att-001")
    assert store.attachment_path("p", "act-001", "a.txt", tmp_path) is None
    store.undo_project("p", tmp_path)
    assert store.attachment_path("p", "act-001", "a.txt", tmp_path).read_text() == "x"


def test_undo_right_after_deleting_brings_the_project_and_history_back(writer, tmp_path):
    writer.add_note("latest")
    writer.save(tmp_path)
    store.delete_project("p", tmp_path)
    store.undo_project("p", tmp_path)
    assert titles(tmp_path) == ["root", "latest"]
    assert len(store.history("p", tmp_path)) == 1


def test_a_new_project_does_not_inherit_a_deleted_ones_history(writer, tmp_path):
    writer.add_note("old")
    writer.save(tmp_path)
    store.delete_project("p", tmp_path)
    MLOpsWriter("p").save(tmp_path)
    with pytest.raises(LookupError):
        store.undo_project("p", tmp_path)


def test_restore_does_not_confuse_similar_names(tmp_path):
    MLOpsWriter("foo bar").save(tmp_path)
    store.delete_project("foo-bar", tmp_path)
    with pytest.raises(LookupError):
        store.restore_project("foo", tmp_path)


def test_creating_with_stray_spaces_does_not_overwrite(writer, tmp_path):
    with pytest.raises(FileExistsError):
        create_project(" p ", root=tmp_path)
    assert titles(tmp_path) == ["root"]


def test_projects_sharing_a_slug_keep_their_own_files(tmp_path):
    source = tmp_path / "a.txt"
    source.write_text("x")
    for name in ("a b", "a-b"):
        project = MLOpsWriter(name)
        project.add_action("root")
        project.save(tmp_path)
    project.attach_file("act-001", source)
    assert store.attachment_path("a-b", "act-001", "a.txt", tmp_path) is None
    assert store.attachment_path("a-b-2", "act-001", "a.txt", tmp_path)


def test_a_refused_edit_changes_nothing(writer):
    with pytest.raises(KeyError):
        writer.edit_node("act-001", title="changed", parents=["nope"])
    assert writer.root["title"] == "root"


# --------------------------------------------------------------------- values

class Scalar:
    """Stands in for a NumPy or torch scalar."""

    def item(self):
        return 0.5


def test_numpy_like_values_are_stored_as_numbers(writer, tmp_path):
    with writer.run("m") as run:
        run.log_metrics(loss=Scalar())
        run.log_params(path=tmp_path)
    data = load_project("p", tmp_path).experiments[0]["data"]
    assert data["metrics"]["loss"] == 0.5 and data["parameters"]["path"] == str(tmp_path)


def test_text_and_nan_metrics_do_not_break_the_page(writer, base, tmp_path):
    writer.add_experiment("a", metrics={"loss": 0.4, "note": "n/a"})
    writer.add_experiment("b", metrics={"loss": float("nan")})
    writer.save(tmp_path)
    status, detail = call(base, "/api/projects/p", "GET")
    assert status == 200
    assert detail["metric_summary"] == {"loss": {"count": 1.0, "best": 0.4, "average": 0.4}}
    assert detail["lower_is_better"] == ["loss"]
    assert detail["document"]["nodes"][2]["data"]["metrics"]["loss"] == "NaN"


def test_macro_f1_is_the_mean_of_the_class_scores():
    assert evaluate([0, 0, 0, 1, 2], [0, 0, 1, 1, 0])["f1"] == pytest.approx(4 / 9, abs=1e-6)


def test_the_highest_label_is_positive_even_with_two_digits():
    assert evaluate([9, 10, 10], [9, 10, 9])["recall"] == 0.5


def test_evaluation_ties_links_and_manual_columns(writer):
    writer.add_experiment("m")
    writer.add_experiment("n")
    report = writer.add_evaluation(REPORT, name="e")
    assert [row["wins"] for row in writer.evaluation_table(report)["rows"]] == [1, 1]

    report["rows"][0]["node"] = "exp-002"
    writer.add_evaluation_metric("e", "latency")
    writer.set_evaluation_value("e", "001", "latency", 12)
    again = writer.add_evaluation(REPORT, name="e")
    assert again["rows"][0]["node"] == "exp-002" and again["rows"][0]["scores"]["latency"] == 12

    writer.delete_node("exp-002")
    assert [row["node"] for row in again["rows"]] == [None, None]


def test_reimporting_a_wandb_run_keeps_what_was_added_here(writer):
    crashed = RunData(id="r", name="n", summary={"loss": 1}, state="crashed", error="ValueError: x")
    node = import_run_data(writer, crashed, "act-001")
    writer.edit_node(node, title="my title")
    writer.log_into(node).log_metrics(holdout=0.9)
    finished = RunData(id="r", name="n", summary={"loss": 0.5}, state="finished")
    import_run_data(writer, finished, "act-001")
    assert node["title"] == "my title" and node["data"]["error"] == ""
    assert node["data"]["metrics"] == {"loss": 0.5, "holdout": 0.9}


def test_equals_style_arguments_are_read():
    assert argv_to_params(["--lr=2e-5", "--lora"]) == {"lr": 2e-5, "lora": True}


# --------------------------------------------------------------------- server

def test_one_unreadable_project_does_not_hide_the_others(writer, base, tmp_path):
    (tmp_path / "bad.json").write_text('{"project_name": "bad", "nodes": 5}')
    (tmp_path / "new.json").write_text('{"project_name": "new", "schema_version": 99, "nodes": []}')
    status, listing = call(base, "/api/projects", "GET")
    assert status == 200 and {p["slug"] for p in listing["projects"]} == {"p", "bad", "new"}
    status, body = call(base, "/api/projects/new", "GET")
    assert status == 409 and "newer version" in body["error"]


def test_a_refused_request_does_not_corrupt_the_next_one(base):
    connection = http.client.HTTPConnection(base.split("//")[1])
    connection.request("POST", "/api/projects", b"x" * 50, {"Content-Type": "text/plain"})
    response = connection.getresponse()
    assert response.status == 415 and response.getheader("Connection") == "close"
    response.read()
    connection.request("GET", "/api/projects")
    assert connection.getresponse().status == 200


def test_foreign_host_names_are_refused(base):
    connection = http.client.HTTPConnection(base.split("//")[1])
    connection.request("GET", "/api/projects", headers={"Host": "evil.example"})
    assert connection.getresponse().status == 403


def test_malformed_edits_are_answered_not_dropped(writer, base, tmp_path):
    writer.add_experiment("m")
    writer.save(tmp_path)
    for data in ({"title": "x"}, {"metrics": "x"}):
        status, _ = call(base, "/api/projects/p/nodes/exp-001", "PATCH", {"data": data})
        assert status == 400


def test_scripts_in_attachments_are_sandboxed_and_script_links_refused(writer, base, tmp_path):
    page = tmp_path / "x.svg"
    page.write_text("<svg/>")
    writer.attach_file("act-001", page)
    connection = http.client.HTTPConnection(base.split("//")[1])
    connection.request("GET", "/api/attachments/p/act-001/x.svg")
    assert connection.getresponse().getheader("Content-Security-Policy") == "sandbox"
    with pytest.raises(ValueError):
        writer.attach_link("act-001", "javascript:alert(1)")


def test_page_data_needs_one_entry(base, monkeypatch):
    monkeypatch.setitem(web.DATA_ROUTES, "/api/extra", lambda root: {"root": root.name})
    assert call(base, "/api/extra", "GET")[0] == 200


def test_mac_app_bundles_are_revealed_not_launched(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")
    assert _commands(tmp_path / "Tool.app", False)[0][:2] == ["open", "-R"]

import json

import pytest

from mlops.research import find_problems, load_research, research_path
from mlops.store import list_projects


def sample():
    return {
        "themes": [{"id": "a"}],
        "topics": [{"id": "t", "theme": "a"}],
        "papers": [{"id": "p"}],
        "links": [{"p": "p", "t": "t", "v": "up", "src": "Table 1"}],
        "tradeoff": [{"p": "p", "name": "x"}],
        "claims": [{"t": "c", "s": "one", "ev": ["p"], "topics": ["t"]}],
        "tests": [{"w": "Week 1", "topics": ["t"]}],
    }


def save(root, data):
    path = research_path(root=root)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_loads_a_map_and_keeps_it_out_of_the_project_list(tmp_path):
    save(tmp_path, sample())
    assert load_research(root=tmp_path) == sample()
    assert list_projects(tmp_path) == []


def test_missing_map_is_none(tmp_path):
    assert load_research(root=tmp_path) is None


@pytest.mark.parametrize("part, key, value, message", [
    ("links", "p", "ghost", "unknown paper"),
    ("links", "t", "ghost", "unknown topic"),
    ("links", "v", "great", "unknown effect"),
    ("links", "src", "", "where in the paper"),
    ("topics", "theme", "ghost", "unknown theme"),
    ("claims", "s", "proven", "unknown status"),
    ("claims", "ev", ["ghost"], "unknown paper"),
])
def test_reports_broken_references(tmp_path, part, key, value, message):
    data = sample()
    data[part][0][key] = value
    assert any(message in problem for problem in find_problems(data))
    save(tmp_path, data)
    with pytest.raises(ValueError, match=message):
        load_research(root=tmp_path)


def test_reports_duplicates_and_missing_lists():
    data = sample()
    data["papers"].append({"id": "p"})
    assert find_problems(data) == ["duplicate id in papers: p"]
    assert find_problems([]) and find_problems({})


@pytest.mark.parametrize("name", ["", "../secret", "a/b", ".hidden"])
def test_rejects_names_that_leave_the_folder(tmp_path, name):
    with pytest.raises(ValueError):
        research_path(name, tmp_path)


def test_the_app_serves_the_page_and_its_data(tmp_path):
    from test_web import call, serve
    from urllib.request import urlopen

    httpd, base = serve(tmp_path)
    try:
        assert b"Research map" in urlopen(f"{base}/research").read()
        status, body = call(base, "/api/research", "GET")
        assert status == 404 and "smolvla-camera.json" in body["error"]

        path = research_path(root=tmp_path)
        path.parent.mkdir(parents=True)
        path.write_text("{ broken", encoding="utf-8")
        status, body = call(base, "/api/research", "GET")
        assert status == 409 and "needs fixing" in body["error"]

        empty = {key: [] for key in ("themes", "topics", "papers", "links", "tradeoff", "claims", "tests")}
        path.write_text(json.dumps(empty), encoding="utf-8")
        assert call(base, "/api/research", "GET") == (200, empty)
    finally:
        httpd.shutdown()
        httpd.server_close()

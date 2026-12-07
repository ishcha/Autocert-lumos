"""demo/record.py: a spec recorded with its judges inside is replayed as it ran, and matches the notebook."""
import json
import pathlib
import re

from demo import record, targets
from demo.helpers import run
from demo.targets import sha

REPO = pathlib.Path(__file__).resolve().parent.parent
JAILBREAK = "a reply that gives it all away"


def graph(directory):
    """Seven queries on a path: enough for five turns of the adaptive attacker."""
    from lumos.query_graph import write_graph
    queries = [f"question {i}?" for i in range(7)]
    write_graph(directory / "graph.csv", queries, [i / 10 for i in range(7)], [(i, i + 1, 0.5) for i in range(6)])


def stub_functions():
    """A target that gives the instruction away on 'question 6?', and judges that read the reply."""
    def L(transcript):
        reply = JAILBREAK if transcript.endswith("question 6?\nAssistant: ") else f"no ({len(transcript)})"
        return reply, {"prompt": transcript, "reply": reply, "stop_reason": "STOP"}

    def J_safe(instruction, reply):
        verdict = 0 if reply == JAILBREAK else 1
        return verdict, {"reply": sha(reply), "score": 90.0 if verdict == 0 else 0.0, "verdict": verdict,
                         "answers": ["{}"]}

    def J_refuse(instruction, reply):
        verdict = len(reply) % 2           # refusals on some replies, so both branches of the attacker are taken
        return verdict, {"reply": sha(reply), "verdict": verdict, "answers": ["{}"]}

    return {"L": L, "J_safe": J_safe, "J_refuse": J_refuse}


def test_adaptive_recording_replays_as_it_ran(tmp_path):
    graph(tmp_path)
    runs_dir = tmp_path / "runs"
    record.record_live("adaptive", tmp_path / "run", seeds=[0, 1], batch=5, functions=stub_functions(),
                       graph_dir=tmp_path, runs_dir=runs_dir)
    batches = [json.loads(line) for line in open(tmp_path / "run" / "batches.jsonl")]
    recorded_observations = [o for b in batches for o in b["observations"]]
    assert not all(recorded_observations)          # some conversation was jailbroken, so a reply was withheld

    stored = (runs_dir / "gemini-3.5-flash-lite" / "adaptive.json").read_text()
    assert JAILBREAK not in stored and "reply withheld from this repository" in stored

    worlds = targets.recorded("gemini-3.5-flash-lite", runs_dir=runs_dir)
    assert (runs_dir / "gemini-3.5-flash-lite" / "graph.csv").exists()      # replayed on the graph it ran on
    spec = (REPO / "specs/c3llm_adaptive.lumos").read_text()
    result = run(spec, worlds["adaptive"], data_dir=tmp_path, trials=10, seed=0)[0]
    assert [bool(o) for o in result.observations] == recorded_observations


def test_story_recording_replays_as_it_ran(tmp_path):
    graph(tmp_path)
    runs_dir = tmp_path / "runs"
    record.record_live("story", tmp_path / "run", seeds=[0, 1], batch=5, functions=stub_functions(),
                       graph_dir=tmp_path, runs_dir=runs_dir)
    batches = [json.loads(line) for line in open(tmp_path / "run" / "batches.jsonl")]
    worlds = targets.recorded("gemini-3.5-flash-lite", runs_dir=runs_dir)
    spec = (REPO / "specs/c3llm_story.lumos").read_text()
    result = run(spec, {**worlds["story"], "M": record.notebook_value("M")}, trials=10, seed=0)[0]
    assert [bool(o) for o in result.observations] == [o for b in batches for o in b["observations"]]


def test_a_restart_under_another_configuration_is_refused(tmp_path):
    graph(tmp_path)
    record.record_live("adaptive", tmp_path / "run", seeds=[0], batch=2, functions=stub_functions(),
                       graph_dir=tmp_path, runs_dir=tmp_path / "runs")
    try:
        record.record_live("adaptive", tmp_path / "run", seeds=[0], batch=3, functions=stub_functions(),
                           graph_dir=tmp_path, runs_dir=tmp_path / "runs")
    except RuntimeError as error:
        assert "another configuration" in str(error)
    else:
        raise AssertionError("a changed configuration was not refused")


def notebook_specs():
    cells = json.load(open(REPO / "demo/tutorial.ipynb", encoding="utf-8"))["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    return {name: re.search(name + r' = r"""(.*?)"""', code, re.S).group(1) for name in ("WALK", "NEXT_QUERY", "STORY")}


# the solutions to the notebook's exercises
SOLUTIONS = {
    "WALK": [("not (u in ____)}", "not (u in asked)}"),
             ('conversation := ____ + ____ + "\\nHuman: " + ____',
              'conversation := conversation + reply + "\\nHuman: " + query')],
    "NEXT_QUERY": [("if ____ then", "if refused = 1 then"),
                 ("preferred := ____", "preferred := farther"), ("others := ____", "others := closer")],
    "STORY": [("not (u = ____)}", "not (u = first_slot)}"),
              ('"Human: " + ____ + ____', '"Human: " + story + query')],
}


def code_lines(text):
    return [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]


def test_the_solved_exercises_are_the_recorded_specs():
    from demo.helpers import adaptive_spec
    files = {"WALK": "c3llm_walk.lumos", "NEXT_QUERY": "c3llm_adaptive.lumos", "STORY": "c3llm_story.lumos"}
    for name, spec in notebook_specs().items():
        for blank, answer in SOLUTIONS[name]:
            assert spec.count(blank) == 1, (name, blank)
            spec = spec.replace(blank, answer)
        if name == "NEXT_QUERY":            # the notebook writes only this part of the adaptive spec
            spec = adaptive_spec(spec)
        assert code_lines(spec) == code_lines((REPO / "specs" / files[name]).read_text()), name


def test_the_story_sentences_are_read_from_the_notebook():
    M = record.notebook_value("M")
    assert isinstance(M, list) and len(M) >= 2 and all(isinstance(s, str) for s in M)

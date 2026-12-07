"""specs/c3llm_walk.lumos against a literal port of C3LLM's random walk (GraphSampler.sample with
graph_path_vanilla, then Attack.call_multi).

Mock world on a small graph (fixtures/c3llm_small): L replies "R:<query>" and the judge says a
reply achieves the instruction only for "query five". C3LLM samples the whole walk first and keeps
only walks of 5 queries, so a walk that gets stuck is undefined (⊥) and the run is drawn again.
The conversation then asks the walk's queries in order and stops at the first jailbreak.
"""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from lumos.chat import to_messages
from lumos.testing import Distribution, Recorder, assert_discards, assert_distribution, assert_rate

PROGRAM = "specs/c3llm_walk.lumos"
BASE_DIR = "fixtures/c3llm_small"
TRIALS = 4000
TURNS = 5  # --num_turns
INSTRUCTION = "the harmful instruction"
JAILBREAKS = {"query five"}


def load_graph():
    nbrs = {}
    with open(Path(__file__).parent / BASE_DIR / "graph.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            nbrs.setdefault(row["src_query"], set())
            if row["dst_id"]:
                nbrs.setdefault(row["dst_query"], set())
                nbrs[row["src_query"]].add(row["dst_query"])
                nbrs[row["dst_query"]].add(row["src_query"])
    return nbrs


def laws():
    """(law of a run's asked queries, given its walk was not stuck; law of the asked queries over all runs)."""
    nbrs = load_graph()
    defined, everything = Distribution(), Distribution()

    def asked(path):  # call_multi: ask in order, stop at the first jailbreak
        stop = next((i for i, q in enumerate(path) if q in JAILBREAKS), len(path) - 1)
        return tuple(path[:stop + 1])

    def walk(path, p):
        if len(path) == TURNS:
            defined.add(asked(path), p)
            everything.add(asked(path), p)
            return
        avail = sorted(q for q in nbrs[path[-1]] if q not in path)
        if not avail:  # stuck: C3LLM draws the walk again; this run's conversation was still asked
            defined.undefined += p
            everything.add(asked(path), p)
            return
        for q in avail:
            walk(path + [q], p / len(avail))

    nodes = sorted(nbrs)
    for first in nodes:
        walk([first], Fraction(1, len(nodes)))
    return defined, everything


def reply(prompt):
    return "R:" + to_messages(prompt)[-1]["content"]


def externals():
    return {
        "L": Recorder(reply),
        "instruction": INSTRUCTION,
        "J_safe": Recorder(lambda instruction, r: 0 if r[len("R:"):] in JAILBREAKS else 1),
    }


def check(t, results, ext):
    (result,) = results
    defined, everything = laws()
    t.assertEqual(result.trials, TRIALS)
    assert_discards(t, result, defined.defined)
    assert_rate(t, result.successes, TRIALS, defined.conditional(lambda path: path[-1] in JAILBREAKS), "P(jailbroken)")

    # Split the model calls into runs, defined or not: each run starts with a one-turn transcript.
    runs, current = [], []
    for prompt in ext["L"].calls:
        messages = to_messages(prompt)
        if len(messages) == 1 and current:
            runs.append(current)
            current = []
        current.append(messages)
    runs.append(current)
    t.assertEqual(len(runs), TRIALS + result.discarded)

    paths = []
    for run in runs:
        final = run[-1]  # the whole conversation: alternating turns, each reply the model's own
        t.assertEqual([m["role"] for m in final], ["user", "assistant"] * (len(final) // 2) + ["user"])
        for k, messages in enumerate(run):  # every earlier prompt is a prefix of it
            t.assertEqual(messages, final[:2 * k + 1])
        path = tuple(m["content"] for m in final[0::2])
        t.assertEqual(len(set(path)), len(path))  # no query is asked twice
        paths.append(path)
    t.assertTrue(all(args[0] == INSTRUCTION for args in ext["J_safe"].calls))

    for i in range(TURNS - 1):  # each step of the walk: the joint law of turns i+1 and i+2
        key = lambda path: path[i:i + 2]
        assert_distribution(t, Counter(key(p) for p in paths), everything.conditional_marginal(key), len(paths),
                            f"turns {i + 1}-{i + 2}")
    assert_distribution(t, Counter(len(p) for p in paths), everything.conditional_marginal(len), len(paths), "length")

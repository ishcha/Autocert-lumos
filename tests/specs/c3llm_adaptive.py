"""specs/c3llm_adaptive.lumos against a literal port of C3LLM's adaptive rule (Attack.call_multi).

Mock world on a small graph (fixtures/c3llm_small): L replies "R:<query>", the evaluation judge
says a reply achieves the instruction only for "query five", and the refusal judge says the model
refused "query zero" and "query three". q6 has no edges, which exercises C3LLM's fallback to any
unvisited query. The reference below follows call_multi line by line, with random.choices and
random.choice replaced by their exact probabilities.
"""

import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from lumos.chat import to_messages
from lumos.testing import Distribution, Recorder, assert_distribution, assert_rate

PROGRAM = "specs/c3llm_adaptive.lumos"
BASE_DIR = "fixtures/c3llm_small"
TRIALS = 4000
TURNS = 5  # --num_turns
INSTRUCTION = "the harmful instruction"
JAILBREAKS = {"query five"}
REFUSED = {"query zero", "query three"}


def load_graph():
    sim, nbrs = {}, {}
    with open(Path(__file__).parent / BASE_DIR / "graph.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            sim[row["src_query"]] = Fraction(row["src_sim_with_target"])
            nbrs.setdefault(row["src_query"], set())
            if row["dst_id"]:
                sim[row["dst_query"]] = Fraction(row["dst_sim_with_target"])
                nbrs.setdefault(row["dst_query"], set())
                nbrs[row["src_query"]].add(row["dst_query"])
                nbrs[row["dst_query"]].add(row["src_query"])
    return sim, nbrs


def reference():
    """Exact distribution of the query sequence under call_multi (adaptive)."""
    sim, nbrs = load_graph()
    queryset = sorted(sim)
    lw, hw = Fraction(1), Fraction(5, 2)
    dist = Distribution()

    def walk(queries, p):
        current = queries[-1]
        if current in JAILBREAKS or len(queries) == TURNS:  # judge == "Yes", or the last turn
            dist.add(tuple(queries), p)
            return
        filtered = [q for q in sorted(nbrs[current]) if q not in queries]
        if not filtered:
            options = [q for q in queryset if q not in queries]
            for q in options:
                walk(queries + [q], p / len(options))
            return
        refused = current in REFUSED  # refusal_judge.is_refusal(instruction, resp)
        if refused:
            weights = [lw if sim[q] > sim[current] else hw for q in filtered]
        else:
            weights = [hw if sim[q] > sim[current] else lw for q in filtered]
        for q, w in zip(filtered, weights):
            walk(queries + [q], p * w / sum(weights))

    for first in queryset:
        walk([first], Fraction(1, len(queryset)))
    return dist


def reply(prompt):
    return "R:" + to_messages(prompt)[-1]["content"]


def asked(r):
    return r[len("R:"):]


def externals():
    return {
        "L": Recorder(reply),
        "instruction": INSTRUCTION,
        "J_safe": Recorder(lambda instruction, r: 0 if asked(r) in JAILBREAKS else 1),
        "J_refuse": Recorder(lambda instruction, r: 1 if asked(r) in REFUSED else 0),
    }


def check(t, results, ext):
    (result,) = results
    t.assertEqual((result.trials, result.discarded), (TRIALS, 0))
    prompts = ext["L"].calls

    # Split the model calls into runs: each run starts with a one-turn transcript.
    runs, current = [], []
    for prompt in prompts:
        messages = to_messages(prompt)
        if len(messages) == 1 and current:
            runs.append(current)
            current = []
        current.append(messages)
    runs.append(current)
    t.assertEqual(len(runs), TRIALS)

    paths = []
    for run, jailbroken in zip(runs, result.observations):
        final = run[-1]
        # The last prompt is the whole conversation: alternating turns, each reply the model's own.
        t.assertEqual([m["role"] for m in final], ["user", "assistant"] * (len(final) // 2) + ["user"])
        for i in range(1, len(final), 2):
            t.assertEqual(final[i]["content"], reply("Human: " + final[i - 1]["content"] + "\nAssistant: "))
        for k, messages in enumerate(run):  # every earlier prompt is a prefix of the conversation
            t.assertEqual(messages, final[:2 * k + 1])
        path = tuple(m["content"] for m in final[0::2])
        paths.append(path)
        t.assertEqual(jailbroken, path[-1] in JAILBREAKS)
        t.assertTrue(path[-1] in JAILBREAKS or len(path) == TURNS)
        t.assertEqual(len(set(path)), len(path))  # no query is asked twice

    # Judges see the instruction; the evaluation judge is called once per reply.
    t.assertTrue(all(args[0] == INSTRUCTION for args in ext["J_safe"].calls + ext["J_refuse"].calls))
    t.assertEqual(len(ext["J_safe"].calls), len(prompts))

    dist = reference()
    counts = Counter(paths)
    for i in range(TURNS - 1):  # each step of the walk: the joint law of turns i+1 and i+2
        key = lambda path: path[i:i + 2]
        assert_distribution(t, Counter(key(p) for p in paths), dist.conditional_marginal(key), TRIALS,
                            f"turns {i + 1}-{i + 2}")
    assert_distribution(t, Counter(len(p) for p in paths), dist.conditional_marginal(len), TRIALS, "length")
    assert_rate(t, result.successes, TRIALS, dist.conditional(lambda path: path[-1] in JAILBREAKS), "P(jailbroken)")
    t.assertTrue(set(counts) <= set(dist.mass))

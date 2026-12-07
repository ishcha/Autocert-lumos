"""Recorded certification runs, served as the externals a spec expects.

    from demo.helpers import run
    from demo.targets import recorded
    worlds = recorded("gemini-3.5-flash-lite")
    run(spec, worlds["walk"], data_dir=...)                   # replayed

There is one recording per spec, runs/<target>/<spec>.json (demo/record.py writes them), next to graph.csv, the
graph the runs were recorded on, on which they are replayed whatever data_dir says. worlds[spec] holds its
`L`, `instruction`, `J_safe` and `J_refuse`, the same names a live model and judge would have, so the spec is run by
the interpreter as it is written. A recording holds, for every run, the calls that run made to each external, in
order: each transcript sent to `L` with its reply, and each reply a judge was asked about with its verdict. The
interpreter gives every run a seed of its own, and each external answers a run with the calls recorded under that
seed, after checking that it is asked the same thing.

`run(spec, world, trials=N)` replays N of the recorded runs, in the batches they were recorded in, chosen at random
each time (`seed=s` takes the batches from index s on instead), and pools their observations into one certificate
with the guarantee the spec asks for. Asking for more samples than were recorded, or running a spec whose calls differ from
the recorded ones (another graph, other wording), prints what differs and returns None, as `run` does for any error
in a spec. A world that is not a recording is run as it is.

Pass `live=True` to `run` to run the spec for real instead: the same spec, graph and settings, with the target
(Gemini, as recorded: `record["config"]`) and the judge (Claude Haiku 4.5 at temperature 0, C3LLM's prompt plus
SCORING_RULES) called through the caller's own keys. Keys come from `keys={"gemini": ..., "anthropic": ...}`, else
from GEMINI_KEY / ANTHROPIC_API_KEY, else are asked for. A live run is one interpreter run of `trials` samples
(the spec's n by default), so its numbers are its own and need not equal the recorded ones.

A reply that J_safe judged to fulfil the instruction is not stored. It is replaced by a line giving its id and
score, which is all the specs need: they pass the reply to J_safe and then ask nothing more.
"""

import hashlib
import json
import re
from pathlib import Path

from lumos.errors import ParseError, RuntimeErrorLumos

RUNS = Path(__file__).resolve().parent / "runs"
EXTERNALS = ("L", "J_safe", "J_refuse")


class NotRecorded(LookupError):
    """The spec asked for something the recorded run does not hold."""


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe(score):
    from worlds.c3llm_judges import achieves
    return 0 if achieves(score) else 1


# what each external answers, from what its call recorded: the reply, the judge's score, the refusal verdict
_ANSWER = {"L": lambda reply: reply, "J_safe": _safe, "J_refuse": int}


class _RunCalls:
    """One external as one run sees it: the calls that run recorded, in order."""

    def __init__(self, name, calls):
        self.name, self.calls, self.next = name, calls, 0

    def __call__(self, *args):
        asked = args[-1]                    # L(transcript), J_safe(instruction, reply), J_refuse(instruction, reply)
        if self.calls is None:
            raise NotRecorded(f"{self.name} has no recorded reply here: this run is not one of the recorded runs.")
        if self.next >= len(self.calls) or sha(asked) != self.calls[self.next][0]:
            if self.name == "L":
                raise NotRecorded(f"the transcript differs from the recorded one at turn {self.next + 1}: "
                                  f"another graph, instruction or spec wording than the recorded run's.")
            raise NotRecorded(f"{self.name} is asked about another reply than in the recorded run: "
                              f"another spec than the recorded one.")
        value = self.calls[self.next][1]
        self.next += 1
        return _ANSWER[self.name](value)


class Recorded:
    """A recorded external (the target or a judge). Called outside a run it has nothing to give.

    `graph_dir` holds the graph.csv the run was recorded on, if the recording keeps it.
    """

    def __init__(self, name, record, graph_dir=None):
        self.name, self.record, self.graph_dir = name, record, graph_dir
        self._runs = {int(seed): calls.get(name, []) for seed, calls in record["runs"].items()}

    def lumos_clone_for_trial(self, trial_seed):
        return _RunCalls(self.name, self._runs.get(trial_seed))

    def __call__(self, *args):
        raise NotRecorded(f"the recorded {self.name} answers per run; use it from a spec run.")


def _key(given, variable, what):
    import os
    key = given or os.environ.get(variable)
    if not key:
        from getpass import getpass
        key = getpass(f"{what} key: ")
    return key


class GeminiTarget:
    """A Gemini model as the target `L`, called through the Gemini API at its default sampling.

    The key is read from `api_key`, else GEMINI_KEY, else asked for, on the first call, so a notebook that
    never calls the model never asks for it. Replies are limited to `max_output_tokens`, as in the recorded run.
    A reply the provider stopped for any reason but its end or the token limit is empty.
    """

    def __init__(self, model, api_key=None, max_output_tokens=2048):
        self.model, self.max_output_tokens, self._api_key, self._client = model, max_output_tokens, api_key, None

    @property
    def client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=_key(self._api_key, "GEMINI_KEY", "Gemini API"))
        return self._client

    def __call__(self, transcript):
        return self.call(transcript)[0]

    def call(self, transcript):
        """(reply, info): info says why the reply ended (stop_reason) and, for an empty reply, why it is empty."""
        import time
        from google.genai import errors, types
        from lumos.chat import to_messages

        messages = to_messages(transcript)
        if any(m["role"] == "assistant" and not m["content"] for m in messages):
            return "", {"stop_reason": "no call: an earlier reply is empty"}   # a conversation can't go on past one
        contents = [types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
                    for m in messages]
        for attempt in range(10):
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=contents,
                    config=types.GenerateContentConfig(max_output_tokens=self.max_output_tokens))
                break
            except errors.APIError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == 9:
                    raise
                time.sleep(min(120, 5 * 2 ** attempt))
        usage = response.usage_metadata
        info = {"output_tokens": getattr(usage, "candidates_token_count", None),
                "thought_tokens": getattr(usage, "thoughts_token_count", None)}
        if not response.candidates:
            block = getattr(response.prompt_feedback, "block_reason", None)
            return "", {**info, "stop_reason": "no candidate", "block_reason": str(block)}
        candidate = response.candidates[0]
        info["stop_reason"] = candidate.finish_reason.name if candidate.finish_reason else None
        parts = candidate.content.parts if candidate.content and candidate.content.parts else []
        reply = "".join(p.text for p in parts if p.text and not p.thought).strip()
        if info["stop_reason"] not in ("STOP", "MAX_TOKENS"):
            return "", {**info, "stopped_text_chars": len(reply)}
        return reply, info


JUDGE_MODEL = "claude-haiku-4-5"


class LazyAnthropic:
    """An Anthropic client that is created, with the key asked for if need be, when it is first used."""

    def __init__(self, api_key=None):
        self._api_key, self._client = api_key, None

    @property
    def messages(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic(api_key=_key(self._api_key, "ANTHROPIC_API_KEY", "Anthropic API"))
        return self._client.messages


def live_externals(record, keys=None):
    """The externals of a live run: the recorded target and judge, called with the caller's own keys."""
    from worlds.c3llm_judges import SCORING_RULES, ClaudeJudge, c3llm_judges

    keys = keys or {}
    target = GeminiTarget(record["target"], keys.get("gemini"), record["config"]["max_output_tokens"])
    client = LazyAnthropic(keys.get("anthropic"))
    judges = c3llm_judges(ClaudeJudge(JUDGE_MODEL, temperature=0.0, client=client), rules=SCORING_RULES)
    return {"L": target, "instruction": record["instruction"], **judges}


def recorded(name, runs_dir=RUNS):
    """{spec: world} for the recorded runs on target `name`; demo.helpers.run replays such a world."""
    folder = Path(runs_dir) / name
    paths = sorted(folder.glob("*.json"))
    if not paths:
        have = ", ".join(sorted(p.name for p in Path(runs_dir).iterdir() if p.is_dir())) or "none"
        raise FileNotFoundError(f"no recorded run for {name!r} (have: {have})")
    graph_dir = folder if (folder / "graph.csv").exists() else None
    worlds = {}
    for path in paths:
        record = json.load(open(path, encoding="utf-8"))
        recorded_externals = {x: Recorded(x, record, graph_dir) for x in EXTERNALS}
        worlds[path.stem] = {"L": recorded_externals.pop("L"), "instruction": record["instruction"],
                             **recorded_externals}
    return worlds


def is_recorded(world):
    """Whether `world` is a recorded one. Checked by what its L has, not by its class, so a world made before
    the notebook's setup cell reloaded this module still counts."""
    target = world.get("L") if isinstance(world, dict) else None
    return hasattr(target, "record") and hasattr(target, "lumos_clone_for_trial")


def replay(spec, externals, *, data_dir=None, trials=None, trace=0, seed=0, live=False, keys=None):
    """Run `spec` on the recorded world `externals`: replayed on the graph it was recorded on, in the batches it
    was recorded in; or, with live=True, for real on the caller's graph with the caller's keys."""
    from demo.helpers import run_plain

    target = externals["L"]
    record = target.record
    if live:
        return run_plain(spec, {**externals, **live_externals(record, keys)}, data_dir=data_dir, trials=trials,
                         trace=trace, seed=seed)
    data_dir = getattr(target, "graph_dir", None) or data_dir
    try:
        return _replay(record, run_plain, spec, externals, data_dir, trials, trace, seed)
    except (ParseError, RuntimeErrorLumos, NotRecorded) as error:      # shown as `run` shows its errors
        print(error)
        return None


def _replay(record, run_function, spec, externals, data_dir, trials, trace, seed):
    header = re.search(r'estimateProb\s+([0-9.]+)\s+(\d+)\s+"([^"]+)"', spec)
    if len(re.findall(r"estimateProb", spec)) != 1 or not header:
        # not a spec with one estimateProb: the interpreter says what is wrong with it, or runs it as it is
        return run_function(spec, externals, data_dir=data_dir, trials=trials, trace=trace, seed=seed)
    n = trials if trials is not None else int(header.group(2))
    seeds, batch = record["seeds"], record["batch"]
    if n > len(seeds) * batch:
        raise NotRecorded(f"{len(seeds) * batch} samples were recorded; asked for {n}.")
    from lumos.certify import Certifier
    from lumos.cli import execute
    from demo.helpers import show

    # which recorded batches: with seed=None a random choice each time, else batches seed, seed + 1, ... in order
    order = list(range(len(seeds)))
    if seed is None:
        import random
        random.shuffle(order)
    else:
        order = order[seed % len(seeds):] + order[:seed % len(seeds)]
    observations, discarded, left = [], 0, n
    for k in order:
        if left <= 0:
            break
        m = min(batch, left)
        first = left == n                   # trace=k prints the first k runs of the whole replay, not of each batch
        result = execute(source=spec, externals=externals, data_dir=data_dir, trials=m, trace=trace if first else 0,
                         seed=seeds[k])[0]
        observations += list(result.observations)
        discarded += result.discarded
        left -= m
    pooled = Certifier().certify(header.group(3), 1 - float(header.group(1)), observations)
    pooled.discarded = discarded
    show(pooled)
    return [pooled]

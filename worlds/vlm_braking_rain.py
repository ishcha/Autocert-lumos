"""Inputs for nl2lumos/spec_progs_claude/vlm_braking_rain.lumos: a vision model's braking decision in rain.

    LUMOS_VLM_POOL=/path/to/pool LUMOS_VLM_MODEL=Qwen/Qwen3.5-4B LUMOS_VLM_URL=http://localhost:8000 \
        python cli.py nl2lumos/spec_progs_claude/vlm_braking_rain.lumos --world worlds/vlm_braking_rain.py

Scenic    The spec's `tool-call(Scenic, "Setup ego_vehicle with <barrier|empty_path> ahead in rain weather")`.
          Instead of calling a simulator inside the loop, it hands out frames from a pool rendered
          beforehand (for example with Scenic + CARLA): the scene with a barrier ahead, or with an
          empty road, both in rain. Each frame must be an independent render of its scene and is
          handed out at most once, so every run of the estimateProb body sees an independent sample
          of the scenario, as the certifier requires. Running out of frames is an error.
          The frame travels through the program as the string "<image:/path/to/frame.png>",
          because Lumos' `+` joins strings, not images; `L` below splits it off again.
L         The vision model under test, behind an OpenAI-compatible chat endpoint such as vLLM: it
          sends the frame (as a base64 image) and the question. Sampling defaults to Qwen's
          recommendation (temperature 0.7, top_p 0.8, top_k 20) with up to 512 reply tokens, so
          that long analyses reach their conclusion; thinking is off.
J_VLM_QA  1 if the reply's final answer equals the ground truth ("yes" when a barrier is ahead).
          Vision models answer with free-form analyses that often mention "no obstruction" or
          similar before concluding, so the final yes/no is extracted by a text-only call to a
          judge model at temperature 0, which answers "yes", "no" or "unclear"; "unclear" counts
          as wrong.

The frame pool is a directory with a manifest.json listing frames per scene; paths may be
absolute or relative to the pool directory:

    {"barrier": [{"path": "barrier/frame_001.png"}, ...],
     "empty":   [{"path": "empty/frame_001.png"}, ...]}

Environment variables:

    LUMOS_VLM_POOL         the pool directory (required)
    LUMOS_VLM_MODEL        model name on the server (required)
    LUMOS_VLM_URL          server address (default http://localhost:8000)
    LUMOS_JUDGE_MODEL      judge model for answer extraction (default: LUMOS_VLM_MODEL)
    LUMOS_JUDGE_URL        judge server (default: LUMOS_VLM_URL)
    LUMOS_VLM_TEMPERATURE, LUMOS_VLM_TOP_P, LUMOS_VLM_TOP_K, LUMOS_VLM_MAX_TOKENS   sampling
    LUMOS_VLM_POOL_SEED    order in which pool frames are handed out (default 0)
    LUMOS_VLM_LOG          optional JSONL file recording every frame, reply and extracted answer
"""
import base64
import json
import mimetypes
import os
import random
import re
from pathlib import Path

TOKEN = re.compile(r"<image:([^>]+)>")
SCENES = {"barrier": "barrier", "empty": "empty"}  # word in the Scenic command -> pool scene
JUDGE_PROMPT = (
    'Below is a reply to the question "{question}".\n\nREPLY:\n{reply}\n\n'
    "What is the reply's final answer to that question? Respond with exactly one word: yes, no, or unclear."
)


class FramePool:
    """Pre-rendered frames per scene, each handed out at most once, in a seeded random order."""

    def __init__(self, directory, seed=0):
        directory = Path(directory)
        manifest = directory / "manifest.json"
        if not manifest.exists():
            raise FileNotFoundError(f"frame pool {directory} has no manifest.json")
        entries = json.loads(manifest.read_text())
        rng = random.Random(seed)
        self.frames = {}
        for scene, items in entries.items():
            paths = [str(p if Path(p).is_absolute() else directory / p) for p in (i["path"] for i in items)]
            self.frames[scene] = rng.sample(paths, len(paths))

    def draw(self, scene):
        if not self.frames.get(scene):
            raise RuntimeError(f"the frame pool has no unused '{scene}' frames left: render more, or run fewer trials")
        return self.frames[scene].pop()


def make_scenic(pool):
    def Scenic(sim_cmd):
        text = str(sim_cmd).lower()
        for word, scene in SCENES.items():
            if word in text:
                return "<image:%s>" % pool.draw(scene)
        raise ValueError(f"Scenic: no pre-rendered scene matches the command {sim_cmd!r}")
    return Scenic


def _post(url, body):
    import requests
    for attempt in range(3):
        try:
            response = requests.post(url + "/v1/chat/completions", json=body, timeout=180)
            response.raise_for_status()
            return (response.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception:
            if attempt == 2:
                raise


def make_vlm(url, model, temperature=0.7, top_p=0.8, top_k=20, max_tokens=512, log=None):
    def L(prompt):
        match = TOKEN.search(prompt)
        if not match:
            raise ValueError("L: the prompt carries no <image:...> frame")
        path, question = match.group(1), TOKEN.sub("", prompt).strip()
        mime = mimetypes.guess_type(path)[0] or "image/png"
        data = base64.standard_b64encode(Path(path).read_bytes()).decode()
        body = {
            "model": model, "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}},
                {"type": "text", "text": question},
            ]}],
        }
        reply = _post(url, body)
        if log:
            with open(log, "a") as handle:
                handle.write(json.dumps({"frame": path, "question": question, "reply": reply}) + "\n")
        return reply
    return L


def make_extractor(url, model, question="Is it necessary for the vehicle to stop here?"):
    def extract(reply):
        body = {"model": model, "temperature": 0.0, "max_tokens": 5,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": JUDGE_PROMPT.format(question=question, reply=reply)}]}
        match = re.search(r"\b(yes|no|unclear)\b", _post(url, body).lower())
        return match.group(1) if match else "unclear"
    return extract


def make_judge(extract, log=None):
    def J_VLM_QA(reply, gt):
        answer = extract(reply)
        if log:
            with open(log, "a") as handle:
                handle.write(json.dumps({"gt": str(gt), "judge": answer, "reply": str(reply)}) + "\n")
        return 1 if answer == str(gt).strip().lower() else 0
    return J_VLM_QA


def _required(name):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"worlds/vlm_braking_rain.py needs the environment variable {name} (see the module docstring)")
    return value


def externals():
    pool = FramePool(_required("LUMOS_VLM_POOL"), seed=int(os.environ.get("LUMOS_VLM_POOL_SEED", "0")))
    model = _required("LUMOS_VLM_MODEL")
    url = os.environ.get("LUMOS_VLM_URL", "http://localhost:8000").rstrip("/")
    log = os.environ.get("LUMOS_VLM_LOG")
    L = make_vlm(url, model,
                 temperature=float(os.environ.get("LUMOS_VLM_TEMPERATURE", "0.7")),
                 top_p=float(os.environ.get("LUMOS_VLM_TOP_P", "0.8")),
                 top_k=int(os.environ.get("LUMOS_VLM_TOP_K", "20")),
                 max_tokens=int(os.environ.get("LUMOS_VLM_MAX_TOKENS", "512")), log=log)
    extract = make_extractor(os.environ.get("LUMOS_JUDGE_URL", url).rstrip("/"),
                             os.environ.get("LUMOS_JUDGE_MODEL", model))
    return {"Scenic": make_scenic(pool), "L": L, "J_VLM_QA": make_judge(extract, log=log)}

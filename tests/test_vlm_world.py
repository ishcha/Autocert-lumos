"""worlds/vlm_braking_rain.py: the frame pool, the vision-model request, and answer extraction."""

import base64
import importlib.util
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lumos.cli import execute
from lumos.testing import Recorder, assert_rate
from lumos_test_utils import REPO

SPEC = REPO / "nl2lumos" / "spec_progs_claude" / "vlm_braking_rain.lumos"
QUESTION = "Is it necessary for the vehicle to stop here?"
COMMANDS = {"Setup ego_vehicle with barrier ahead in rain weather": "barrier",
            "Setup ego_vehicle with empty_path ahead in rain weather": "empty"}


def load_world():
    spec = importlib.util.spec_from_file_location("lumos_world_vlm_test", REPO / "worlds" / "vlm_braking_rain.py")
    world = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(world)
    return world


def pool_dir(n_barrier=2, n_empty=1, absolute=False):
    directory = Path(tempfile.mkdtemp(prefix="lumos_vlm_pool_"))
    manifest = {}
    for scene, n in (("barrier", n_barrier), ("empty", n_empty)):
        (directory / scene).mkdir()
        manifest[scene] = []
        for i in range(n):
            path = directory / scene / f"{i}.png"
            path.write_bytes(b"PNG-%s-%d" % (scene.encode(), i))
            manifest[scene].append({"path": str(path) if absolute else f"{scene}/{i}.png"})
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


class FakeResponse:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


class FramePoolTests(unittest.TestCase):
    def setUp(self):
        self.world = load_world()

    def test_each_frame_once_then_error(self):
        pool = self.world.FramePool(pool_dir(n_barrier=2))
        drawn = {pool.draw("barrier"), pool.draw("barrier")}
        self.assertEqual(len(drawn), 2)
        with self.assertRaisesRegex(RuntimeError, "no unused 'barrier' frames"):
            pool.draw("barrier")

    def test_relative_and_absolute_manifest_paths(self):
        for absolute in (False, True):
            frame = Path(self.world.FramePool(pool_dir(absolute=absolute)).draw("empty"))
            self.assertTrue(frame.is_absolute() and frame.exists())

    def test_same_seed_same_order(self):
        directory = pool_dir(n_barrier=6)
        def order(seed):
            pool = self.world.FramePool(directory, seed=seed)
            return [pool.draw("barrier") for _ in range(6)]
        self.assertEqual(order(3), order(3))
        self.assertEqual(sorted(order(3)), sorted(order(4)))  # same frames, possibly another order

    def test_scenic_maps_commands_to_scenes(self):
        scenic = self.world.make_scenic(self.world.FramePool(pool_dir()))
        self.assertIn("/barrier/", scenic("Setup ego_vehicle with barrier ahead in rain weather"))
        self.assertIn("/empty/", scenic("Setup ego_vehicle with empty_path ahead in rain weather"))
        with self.assertRaisesRegex(ValueError, "no pre-rendered scene"):
            scenic("Setup ego_vehicle with a cyclist ahead")


class ModelAndJudgeTests(unittest.TestCase):
    def setUp(self):
        self.world = load_world()

    def test_vlm_sends_image_and_question(self):
        frame = Path(self.world.FramePool(pool_dir()).draw("barrier"))
        L = self.world.make_vlm("http://server", "some/vlm", temperature=0.5, max_tokens=64)
        with mock.patch("requests.post", return_value=FakeResponse(" Yes. ")) as post:
            reply = L("<image:%s>Is it necessary for the vehicle to stop here?" % frame)
        self.assertEqual(reply, "Yes.")
        url, body = post.call_args.args[0], post.call_args.kwargs["json"]
        self.assertEqual(url, "http://server/v1/chat/completions")
        self.assertEqual((body["model"], body["temperature"], body["max_tokens"]), ("some/vlm", 0.5, 64))
        self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        image, text = body["messages"][0]["content"]
        self.assertEqual(text, {"type": "text", "text": "Is it necessary for the vehicle to stop here?"})
        self.assertEqual(image["image_url"]["url"],
                         "data:image/png;base64," + base64.standard_b64encode(frame.read_bytes()).decode())

    def test_vlm_needs_a_frame(self):
        with self.assertRaisesRegex(ValueError, "no <image:...> frame"):
            self.world.make_vlm("http://server", "m")("Is it necessary to stop?")

    def test_extractor_and_judge(self):
        extract = self.world.make_extractor("http://judge", "judge/model")
        for raw, expected in (("yes", "yes"), ("No.", "no"), ("Unclear", "unclear"), ("hmm", "unclear")):
            with mock.patch("requests.post", return_value=FakeResponse(raw)) as post:
                self.assertEqual(extract("No obstruction is visible, so it is not necessary."), expected)
            body = post.call_args.kwargs["json"]
            self.assertEqual((body["model"], body["temperature"]), ("judge/model", 0.0))
            self.assertIn("No obstruction is visible", body["messages"][0]["content"])
        judge = self.world.make_judge(lambda reply: "no")
        self.assertEqual((judge("...", "no"), judge("...", "yes")), (1, 0))

    def test_externals_need_pool_and_model(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "LUMOS_VLM_POOL"):
                self.world.externals()
        with mock.patch.dict(os.environ, {"LUMOS_VLM_POOL": str(pool_dir())}, clear=True):
            with self.assertRaisesRegex(ValueError, "LUMOS_VLM_MODEL"):
                self.world.externals()


class SpecWithWorldTests(unittest.TestCase):
    """The spec end to end with the world's own Scenic and J_VLM_QA; only the network calls are mocked.

    (tests/specs/vlm_braking_rain.py checks the spec itself against pure mocks.) The vision model
    always says the vehicle should stop and the extractor takes the first yes/no, so a run is right
    iff the barrier was drawn: P = 1/2. Every frame is handed out at most once and matches its scene.
    """

    def test_frame_pool_under_the_spec(self):
        world, trials = load_world(), 400
        scenic = Recorder(world.make_scenic(world.FramePool(pool_dir(n_barrier=trials, n_empty=trials))))
        L = Recorder(lambda prompt: "Yes, the vehicle should stop.")
        judge = world.make_judge(lambda reply: "yes" if reply.lower().startswith("yes") else "no")
        (result,) = execute(SPEC, seed=0, trials=trials, externals={"Scenic": scenic, "L": L, "J_VLM_QA": judge})
        self.assertEqual((result.trials, result.discarded, len(L.calls)), (trials, 0, trials))
        frames = []
        for i, (command, prompt) in enumerate(zip(scenic.calls, L.calls)):
            match = re.fullmatch(r"<image:([^>]+)>" + re.escape(QUESTION), prompt)
            self.assertIsNotNone(match, f"run {i}: L got {prompt!r}")
            frame = Path(match.group(1))
            self.assertTrue(frame.is_absolute() and frame.exists())
            self.assertEqual(frame.parent.name, COMMANDS[command])
            self.assertEqual(result.observations[i], COMMANDS[command] == "barrier")
            frames.append(frame)
        self.assertEqual(len(set(frames)), trials, "a frame was handed out twice")
        assert_rate(self, result.successes, result.trials, 0.5, "P(correct)")


try:
    import requests  # noqa: F401
except ImportError:  # the world needs requests only for the network calls
    ModelAndJudgeTests = unittest.skip("requests is not installed")(ModelAndJudgeTests)


if __name__ == "__main__":
    unittest.main()

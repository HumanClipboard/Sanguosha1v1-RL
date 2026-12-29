import json
import random
import sys
import unittest
from threading import Event
from unittest.mock import Mock, patch

from fastapi import HTTPException
from pydantic import ValidationError

from sgs import server
from sgs._native import Arena
from sgs.battle import Battle, simulate
from sgs.replay import digest


class Studio(unittest.TestCase):
    def test_battle_shared_gpu_fallback(self):
        import numpy as np
        try:
            import torch
        except ImportError:
            self.skipTest("Optional model dependencies are not installed")

        model = Mock(version=7, needs_events=True, deck="standard")
        gpu = model.for_device.return_value
        gpu.version = 7
        gpu.batch.side_effect = torch.cuda.OutOfMemoryError()
        cancel = Event()
        reports = []

        def predict(view):
            cancel.set()
            return [np.array([1.0])] * len(view.entities), None

        model.batch.side_effect = predict
        cfg = Battle(seed=42, hp=4, games=10)
        self.assertEqual(cfg.device, "auto")
        with patch("sgs.battle.select_models", return_value=(model, model)), \
             patch("torch.cuda.is_available", return_value=True):
            simulate(cfg, cancel, reports.append)
        model.for_device.assert_called_once_with("cuda")
        gpu.batch.assert_called_once()
        model.batch.assert_called_once()
        self.assertEqual(len(model.batch.call_args.args[0].entities), 10)
        self.assertEqual([r["device"] for r in reports if "device" in r], ["cuda", "cpu"])

    def test_table_catalog_on_both_decks(self):
        with patch.object(sys, "path", [str(server.root), *sys.path]):
            import launch_web

        launch_web.check_roster()
        catalog = json.loads((server.root / "crates/engine/src/heroes.json").read_text("utf-8"))
        self.assertEqual(server.roster(), catalog)
        for deck in ("standard", "no-muniu"):
            for hero in catalog:
                for rival in catalog:
                    with self.subTest(deck=deck, hero=hero, rival=rival):
                        match = server.Match(seed=42, hp=10, hero=hero, rival=rival)
                        with patch.object(server, "table_deck", return_value=deck), patch.object(server, "table"):
                            state = server.new(match)
                            self.assertEqual((state["hero"], state["rival"]), (hero, rival))
                            action = -1 if state["ai"] else 0
                            self.assertEqual(server.table.advance(action, 1)["index"], 1)

        with patch.object(launch_web, "ROOT", server.root), patch("sgs.no_muniu._native.HEROES_JSON", "{}"):
            with self.assertRaisesRegex(SystemExit, "武将表"):
                launch_web.check_roster()

    def test_launcher_skips_services_with_old_inference_code(self):
        with patch.object(sys, "path", [str(server.root), *sys.path]):
            import launch_web

        with (
            patch.dict("os.environ", SGS_RL_4090="1", SGS_LOCAL_MODELS="0"),
            patch.object(launch_web, "HTTPConnection") as connection,
        ):
            response = connection.return_value.getresponse.return_value
            response.status = 200
            current = server.studio()
            response.read.return_value = json.dumps(current).encode()
            self.assertTrue(launch_web.existing(8000))
            current["revision"] = "previous"
            response.read.return_value = json.dumps(current).encode()
            self.assertFalse(launch_web.existing(8000))
            del current["revision"]
            response.read.return_value = json.dumps(current).encode()
            self.assertFalse(launch_web.existing(8000))

    def test_events_replay(self):
        rng = random.Random(42)
        for seed in range(20):
            spec = (seed, seed % 2, 10, ("sunjian", "shenganning")[seed // 2 % 2])
            env, control = Arena([spec]), Arena([spec])
            while env.status()[0][-1] < 0:
                i = rng.randrange(env.status()[0][1])
                events = env.render_step(i)
                for kind, _, _, card, _ in events:
                    if kind in ("draw", "store"):
                        self.assertIsNone(card)
                control.step([i])
                self.assertEqual(env.snapshot(0), control.snapshot(0))
        env = Arena([(42, 0, 10000)])
        events = env.render_step(2)
        self.assertEqual(
            [e[0] for e in events], ["discardMany", "draw"] + ["discard"] * 5 + ["draw"]
        )
        self.assertEqual(events[-1][-1], 2)

    def test_seat(self):
        state = server.new(server.Match(seed=42, hp=10000))
        self.assertEqual(len(state["cards"]), 4)
        self.assertNotIn("deck", state)
        state = server.step(1, 0)
        self.assertEqual(state["choices"], [])
        self.assertEqual(state["cards"], [])
        with self.assertRaises(HTTPException):
            server.step(1, 0)

    def test_generic_skill_table_controls(self):
        def choose(state, verb):
            index = next(i for i, m in enumerate(state["choices"]) if m["verb"] == verb)
            return server.step(index, state["index"])

        state = server.new(server.Match(seed=5, hero="sunquan", rival="yingzi4"))
        skill, = [m for m in state["choices"] if m["verb"] == "Invoke"]
        self.assertEqual((skill["skill"], skill["card"], skill["ref"]), ("Zhiheng", None, 0))
        state = choose(state, "Invoke")
        self.assertEqual((state["choice"], state["skill"]), ("PickMany", "Zhiheng"))
        self.assertTrue(all(m["verb"] == "Pick" for m in state["choices"]))
        state = choose(state, "Pick")
        self.assertEqual((state["remaining"], state["events"]), (1, []))
        state = choose(state, "Confirm")
        self.assertEqual([event[0] for event in state["events"]], ["zhiheng", "discard", "draw"])
        self.assertEqual(state["players"][0]["skills"]["Zhiheng"], [1, 0, 0])
        self.assertIsNone(state["skill"])
        state = server.new(server.Match(seed=5, hero="yingzi4", rival="sunquan"))
        self.assertEqual((state["choice"], state["skill"]), ("Invoke", "Yingzi"))
        self.assertEqual(len(choose(state, "Invoke")["home"]), 7)
        state = server.new(server.Match(seed=5, hero="sunquan", rival="yingzi4", seat=1))
        self.assertEqual((state["choice"], state["skill"], state["choices"]), (None, None, []))

    def test_seed_modes(self):
        paired = Battle(seed=42, hp=4)
        self.assertEqual([paired.deal(i)[0] for i in range(100)],
                         [42 + i // 2 for i in range(100)])
        cfg = Battle(seed=42, hp=4, seat="random")
        deals = [cfg.deal(i) for i in range(100)]
        self.assertEqual(len({s[0] for s in deals}), 100)
        self.assertEqual([s[1] for s in deals], [0, 1] * 50)
        restored = Battle(**cfg.model_dump())
        self.assertEqual([restored.deal(i) for i in range(100)], deals)
        self.assertNotEqual(Battle(seed=43, hp=4, seat="random").deal(0), deals[0])
        out = []
        simulate(Battle(seed=42, hp=4, seat="random", games=133),
                 Event(), out.append)
        self.assertEqual([g["finished"] for g in out[-1]["groups"]], [133, 67, 66])

    def test_slot_order_and_validation(self):
        specs = [(i, i % 2, 4) for i in range(40)]
        arena = Arena(specs)
        old = arena.observe()
        for slots, actions in (([0, 0], [0, 0]), ([40], [0]), ([0, 1], [0, 999]), ([0], [])):
            with self.assertRaises(ValueError):
                arena.advance_ready(slots, actions)
            self.assertEqual(arena.observe(), old)
        ids = list(range(37, -1, -1))
        states = arena.advance_ready(ids, [0]*len(ids))
        for i, (seat, result, count) in zip(ids, states, strict=True):
            ref = Arena([specs[i]])
            ref.step([0])
            n = 1
            while ref.status()[0][-1] < 0 and ref.status()[0][1] == 1:
                ref.step([0])
                n += 1
            self.assertEqual((seat, result, count), (ref.status()[0][0], ref.status()[0][-1], n))
            self.assertEqual(arena.observe_selected([i]), ref.observe())
        self.assertEqual(arena.observe_selected([38, 39]), Arena(specs[-2:]).observe())

    def test_replay(self):
        for hero in ("sunjian", "shenganning"):
            for seat in (0, 1):
                g = server.new(server.Match(seed=42, hp=8, seat=seat, watch=True, hero=hero))
                with self.assertRaises(HTTPException):
                    server.review()
                while g["result"] < 0:
                    g = server.step(-1, g["index"])
                expected = digest(server.table.env, version=3)
                self.assertEqual(server.review()["total"], g["index"])
                server.seek(g["index"] // 2)
                server.seek(0)
                for step in range(g["index"]):
                    server.step(-1, step)
                self.assertEqual(digest(server.table.env, version=3), expected)
                with self.assertRaises(HTTPException):
                    server.seek(g["index"] + 1)

    def test_retired_routes_disabled(self):
        self.assertFalse(any(getattr(r, "path", "").startswith(("/api/train", "/api/remote")) for r in server.app.routes))
        with self.assertRaises(ValidationError):
            server.Match(seed=42, hp=40, run="retired")

    def test_table_policy_cache(self):
        from types import SimpleNamespace
        from sgs import table_policy

        table_policy.clear_cache()

        def fake_restore(data, _version):
            ver = int(data.decode())
            model = SimpleNamespace(version=ver)
            return ("blank4", "blank4"), (model, model)

        calls = []

        def fake_dispatch(payload):
            calls.append(payload["id"])
            return payload["id"].split("@")[1].encode()

        with (
            patch("sgs.jobs.dispatch", side_effect=fake_dispatch),
            patch("sgs.enable_model"),
            patch("sgs_rl.policy.load_pair", side_effect=fake_restore),
        ):
            first = table_policy.load_pair("demo@10")
            second = table_policy.load_pair("demo@10")
            self.assertIs(first, second)
            self.assertEqual(calls, ["demo@10"])

            newer = table_policy.load_pair("demo@11")
            self.assertEqual(newer[1][0].version, 11)
            self.assertEqual(calls, ["demo@10", "demo@11"])

            table_policy.clear_cache()
            table_policy.load_pair("demo@10")
            self.assertEqual(calls, ["demo@10", "demo@11", "demo@10"])
        table_policy.clear_cache()

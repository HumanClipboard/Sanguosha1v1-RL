import io
import json
import math
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from sgs.config import Settings
from sgs.env import training_engine
from sgs.heroes import ROSTER, scenario
from sgs.records import dump, read, rows, run_lock, training_active

from sgs_rl.checkpoint import commit, load_initial, restore
from sgs_rl.device_features import DeviceFeatures
from sgs_rl.league import League, Record, elo_update, evaluate, paired_deals
from sgs_rl.ppo import Learner, entropy_coefficient, policy_objective, training_parts
from sgs_rl.returns import Decision, Trajectory, gae
from sgs_rl.rollout import Collector, opponent_pool
from sgs_rl.supervision import GROUP_MAP
from sgs_rl.train import Worker, initial_checkpoint, main, options, use_compile_ppo


def setUpModule():
    torch.set_num_threads(2)


def small(**changes):
    return Settings(
        **(
            dict(
                tables=4,
                budget=32,
                batch=16,
                epochs=1,
                width=64,
                heads=4,
                layers=2,
                critic_layers=3,
                rival="shenganning",
                eval_pairs=2,
                freeze_every=1,
                history=0.4,
            )
            | changes
        )
    )


class Objectives(unittest.TestCase):
    def test_fixed_duel_base(self):
        args, cfg = options(["duel", "--hero", "sunquan", "--rival", "yingzi4"])
        with TemporaryDirectory() as tmp:
            runs = Path(tmp)
            checkpoint = runs / "base" / "state.pt"
            self.assertIsNone(initial_checkpoint(args, cfg, runs))
            checkpoint.parent.mkdir()
            with self.assertRaises(FileNotFoundError):
                initial_checkpoint(args, cfg, runs)
            checkpoint.touch()
            self.assertEqual(initial_checkpoint(args, cfg, runs), checkpoint)
            self.assertIsNone(
                initial_checkpoint(args, cfg.model_copy(update={"hero_pool": ("sunquan", "yingzi4")}), runs)
            )
            self.assertIsNone(initial_checkpoint(args, cfg.model_copy(update={"typed_mixers": False}), runs))
            args.warm_start = Path("other.pt")
            self.assertEqual(initial_checkpoint(args, cfg, runs), args.warm_start)
            args.resume, args.warm_start = True, None
            self.assertIsNone(initial_checkpoint(args, cfg, runs))

    def test_fixed_blank_duel_has_no_skills_in_either_seat_or_deck(self):
        _, cfg = options(["mirror", "--hero", "blank4", "--rival", "blank4"])
        self.assertEqual((cfg.hero, cfg.rival, cfg.levels, cfg.hero_pool), ("blank4", "blank4", (4,), ()))
        self.assertNotIn("blank4", ROSTER)
        for deck in ("standard", "no-muniu"):
            for seat in (0, 1):
                spec = scenario(42, seat, 1000, cfg.hero, cfg.rival)
                self.assertEqual(spec, (42, seat, 4, "blank4", "blank4"))
                arena = training_engine(deck).Arena(
                    [spec, (43, seat, 25, "blank4", "blank4"), scenario(44, seat, 25, "blank4")]
                )
                for index in range(3):
                    for i, p in enumerate(json.loads(arena.snapshot(index))["p"]):
                        hp = 25 if index == 2 and i != seat else 4
                        self.assertEqual(
                            (p["hp"], p["max"], p["skills"], p.get("general", "Blank")), (hp, hp, [], "Blank")
                        )

    def test_response_is_attributed_until_next_decision_and_censored_if_unresolved(self):
        def sample(seat=0):
            return Decision(None, None, None, None, seat, seat, 0, 0.0, 0.0, 2, (4, 3), 0)

        t = Trajectory()
        equip, attack, dodge = sample(), sample(), sample(1)
        t.add(equip)
        t.observe((0, 3, 2, 4, 3, -1), [0, 0])
        self.assertEqual(equip.dynamics[2], 0)
        t.add(attack)
        t.observe((1, 2, 2, 4, 3, -1), [0, 0])
        self.assertEqual(attack.dynamics[2], -1)
        t.add(dodge)
        t.observe((0, 5, 2, 4, 3, -1), [0, 1])
        t.observe((1, 2, 3, 4, 3, -1), [0, 1])
        self.assertEqual([d.dynamics[2] for d in (equip, attack, dodge)], [0, 1, 0])
        self.assertEqual(attack.dynamics[:2], (4, 4))
        t = Trajectory()
        pending = sample()
        t.add(pending)
        t.observe((1, 3, 2, 4, 3, -1), [0, 0])
        t.finish(small(), -1, 2, 1, 0.3)
        self.assertEqual(pending.dynamics, (-1, -1, -1, -1))

    def test_pfsp_recent_score_forgets_stale_results(self):
        old = Record()
        for _ in range(200):
            old.update(0, 1)
        self.assertGreater(old.weight, 0.9)
        for _ in range(150):
            old.update(0, 0)
        self.assertGreater(old.recent_score, 0.9)
        self.assertEqual(old.games, 350)
        self.assertLess(old.weight, 0.01)
        before = vars(old).copy()
        old.update(0, 3)
        self.assertEqual(vars(old), before)

    def test_gae_truncation_draw_and_seats(self):
        self.assertEqual(gae([0.0, 0.0], 1, -9.0, 0.5, 1.0), [0.5, 1.0])
        self.assertEqual(gae([1.0, 0.5], 0, 9.0, 0.5, 1.0), [-1.0, -0.5])
        self.assertEqual(gae([0.0, 0.0], None, 0.8, 0.5, 0.5), [0.1, 0.4])
        self.assertEqual(gae([1.0, 0.5], -1, 0.8, 0.5, 0.0), [-0.75, -1.5])
        cfg = small()
        for end in (0, 1, 2, 3, -1):
            tr = Trajectory()
            for seat in (0, 1):
                tr.add(Decision(None, None, None, None, seat, seat, 0, 0.0, 0.0, 2, (4, 3), 0))
            tr.observe((0, 2, 3, 2, 4, -1), [0, 1])
            tr.finish(cfg, end, 4, 1, 0.4)
            left, right = tr.seats[0][0], tr.seats[1][0]
            self.assertAlmostEqual(left.target, -right.target)
            self.assertEqual(left.dynamics[:3], (2, 5, 1))
            self.assertEqual(right.dynamics[:3], (5, 2, 0))
            if end in (-1, 3):
                self.assertAlmostEqual(right.target, 0.4 * cfg.gamma)
                self.assertEqual(left.dynamics[-1], -1)
                self.assertIsNone(left.outcome)
            else:
                self.assertEqual(left.target, (1, -1, 0)[end])
                self.assertEqual(left.dynamics[-1], 2)

    def test_normalized_entropy_clipping_and_cosine(self):
        x = torch.tensor([[0.0, 0.0, -1e9], [0.0, 0.0, 0.0]])
        old = torch.tensor([0.25, 2 / 3]).log()
        loss, entropy, kl, clipped = policy_objective(
            x, x > -1e8, torch.tensor([0, 1]), old, torch.tensor([1.0, -1.0]), 0.2
        )
        torch.testing.assert_close(loss, torch.tensor([-1.2, 0.8]))
        torch.testing.assert_close(entropy, torch.ones(2))
        self.assertTrue((kl > 0).all() and (clipped == 1).all())
        cfg = small()
        self.assertAlmostEqual(entropy_coefficient(cfg, 0), cfg.entropy_coef)
        self.assertAlmostEqual(entropy_coefficient(cfg, 0.5), 0.625 * cfg.entropy_coef)
        self.assertAlmostEqual(entropy_coefficient(cfg, 1), 0.25 * cfg.entropy_coef)

    def test_pfsp_and_paired_seed_selection(self):
        hard, easy = Record(), Record()
        for _ in range(6):
            hard.update(0, 1)
            easy.update(0, 0)
        hard.update(0, 3)
        self.assertEqual(hard.games, 6)
        self.assertGreater(hard.weight, easy.weight)
        self.assertEqual(elo_update(1000.0, 1000.0, 0.5), 1000.0)
        self.assertEqual(elo_update(1000.0, 1000.0, None), 1000.0)
        self.assertGreater(elo_update(1000.0, 1000.0, 0.55), 1000.0)
        cfg = small(hero_pool=tuple(ROSTER), eval_pairs=2 * len(ROSTER) ** 2)
        matches = set()
        deals = list(paired_deals(cfg, 3))
        for (a, s1), (b, s2) in zip(deals[::2], deals[1::2], strict=True):
            self.assertEqual((a[0], a[2:]), (b[0], b[2:]))
            self.assertNotEqual(a[1], b[1])
            self.assertNotEqual(s1, s2)
            matches.add((a[3], a[4], s1 ^ a[1]))
        self.assertEqual(len(matches), 2 * len(ROSTER) ** 2)

    def test_configuration_presets_and_defaults(self):
        _, cfg = options(["new"])
        self.assertEqual((cfg.width, cfg.layers, cfg.heads, cfg.critic_layers), (128, 4, 4, 3))
        self.assertEqual((cfg.compact, cfg.tables, cfg.batch, cfg.lr), (True, 1024, 2048, 0.00022))
        self.assertTrue(cfg.typed_mixers)
        self.assertTrue(Settings(**cfg.model_dump()).typed_mixers)
        _, cfg = options(["shared", "--preset", "compact"])
        self.assertTrue(cfg.compact)
        self.assertNotIn("typed_mixers", cfg.model_dump())
        self.assertFalse(Settings(**cfg.model_dump()).typed_mixers)
        _, cfg = options(["base", "--preset", "v1-base"])
        self.assertNotIn("compact", cfg.model_dump())
        self.assertNotIn("typed_mixers", cfg.model_dump())
        self.assertEqual((cfg.width, cfg.layers, cfg.heads, cfg.critic_layers), (192, 6, 6, 4))
        self.assertEqual(
            (cfg.gamma, cfg.lam, cfg.tables, cfg.history, cfg.pool_size), (0.995, 0.95, 512, 0.2, 40)
        )
        self.assertEqual((cfg.eval_every, cfg.eval_pairs), (50, 256))
        _, cfg = options(["check", "--preset", "v1-fast", "--heroes", "all"])
        self.assertEqual(cfg.hero_pool, tuple(ROSTER))
        self.assertEqual((cfg.width, cfg.layers, cfg.heads, cfg.critic_layers), (128, 4, 4, 3))
        _, cfg = options(["check", "--hp", "4", "--hero", "wuluxun"])
        self.assertIsNone(cfg.rival)
        self.assertEqual(cfg.levels, (4,))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            dump(path, {"hero_pool": ["wuzhugeliang", "sunjian"], "budget": 512})
            _, cfg = options(["joint", "--config", str(path), "--preset", "smoke", "--budget", "256"])
            self.assertEqual((cfg.hero, cfg.rival, cfg.budget), ("wuzhugeliang", "sunjian", 256))
        with patch("sys.stderr", io.StringIO()):
            for argv in (["--heroes", "all", "--hp", "5"], ["--heroes", "all", "--rival", "blank"]):
                with self.assertRaises(SystemExit):
                    options(["check", *argv])
        for legacy in (dict(pool_size=41), dict(algorithm="search"), dict(group_alpha=0.2)):
            cfg = Settings.archived(legacy)
            with self.assertRaises(ValueError):
                cfg.validate_training()


class TrainingIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.cfg = small()
        torch.manual_seed(3)

    def test_parallel_rollout_keeps_positions_actions_targets_and_cache_pins(self):
        cfg = small(compact=True, typed_mixers=True, tables=320, budget=1280, history=0.2)
        model = Learner(cfg, "cpu")
        model.inference_batch = 512
        model.opponent_cache_size = 8
        league = League(model, self.folder)
        for version in range(6):
            league.freeze(version, set())
        for _ in range(2):
            for version in range(6):
                league.opponent(version)
        self.assertEqual(league.loads, 6)

        def run(workers):
            model.rollout_workers = workers
            model.rollout_pipeline = bool(workers)
            torch.manual_seed(42)
            c = Collector(model, league, random.Random(119), 4)
            with opponent_pool(model) as pool:
                data, stats = c.collect(4, executor=pool)
            stats.pop("engine_s")
            self.assertEqual(stats.pop("rollout_workers"), workers)
            self.assertEqual(stats.pop("overlapped_steps") > 0, bool(workers))
            return (c.boards.digest(), c.rng.getstate(), torch.get_rng_state().tolist()), data, stats

        plain, left, reference = run(0)
        model.device_features = DeviceFeatures(model.vocab, "cpu")
        model.belief_projection = torch.as_tensor(GROUP_MAP, dtype=torch.float32)
        parallel, right, actual = run(2)
        self.assertEqual(plain, parallel)
        self.assertEqual(reference, actual)
        for a, b in zip(left, right, strict=True):
            for key in ("action", "old_logp", "value", "target", "advantage", "dynamics", "outcome"):
                self.assertEqual(getattr(a, key), getattr(b, key))
            for key in ("prior", "belief", "hidden"):
                np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def test_rollout_pipeline_falls_back_for_multiple_inference_batches(self):
        model = Learner(small(tables=12, budget=48, history=0.5), "cpu")
        model.inference_batch = 4
        model.rollout_pipeline = True
        league = League(model, self.folder)
        league.freeze(0, set())
        collector = Collector(model, league, random.Random(119), 4)
        samples, report = collector.collect(4)
        self.assertGreaterEqual(len(samples), model.cfg.budget)
        self.assertTrue(report["opponents"])
        self.assertEqual(report["overlapped_steps"], 0)

    def test_compact_prefetch_balances_tail_preserves_gradients_and_restores(self):
        cfg = small(compact=True, epochs=2)
        plain = Learner(cfg, "cpu", micro_batch=5, prefetch=False)
        torch.manual_seed(3)
        ahead = Learner(cfg, "cpu", micro_batch=5, prefetch=True)
        league = League(plain, self.folder)
        league.freeze(0, set())
        rng = random.Random(119)
        collector = Collector(plain, league, rng, 3)
        samples, _ = collector.collect(3)
        samples = samples[:31]
        order = list(reversed(range(17)))
        parts = list(training_parts(order, samples, 16, 5, True))
        self.assertEqual([i for _, idx in parts for i in idx], order)
        self.assertEqual([len(b) for b, idx in parts if b[0] == idx[0]], [9, 8])
        a = plain.update(samples, 0.2, random.Random(99))
        b = ahead.update(samples, 0.2, random.Random(99))
        self.assertEqual(a, b)
        self.assertEqual(a[0]["policy_steps"], 4)
        path = self.folder / "state.pt"
        commit(path, plain, league, collector, {"course": {"hp": 3}})
        resumed = Learner(cfg, "cpu")
        replay, _ = restore(path, resumed, League(resumed, self.folder), random.Random())
        self.assertEqual(replay.boards.digest(), collector.boards.digest())
        for x, y in zip(
            ahead.public_params + ahead.critic_params,
            resumed.public_params + resumed.critic_params,
            strict=True,
        ):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_length_sort_preserves_optimizer_steps_labels_and_shuffle(self):
        cfg = small(compact=True, typed_mixers=True, batch=16, epochs=2, budget=48)
        plain = Learner(cfg, "cpu", micro_batch=5, prefetch=False)
        torch.manual_seed(3)
        sorted_model = Learner(cfg, "cpu", micro_batch=5, prefetch=True)
        sorted_model.sort_micro_batches = True
        league = League(plain, self.folder)
        league.freeze(0, set())
        samples, _ = Collector(plain, league, random.Random(9), 3).collect(3)
        samples = samples[:37]
        order = list(reversed(range(len(samples))))
        lengths = [len(d.view.entities) + len(d.hidden) + len(d.view.actions) for d in samples]
        parts = list(training_parts(order, samples, 16, 5, True, lengths))
        groups = [b for b, idx in parts if b[0] == idx[0]]
        self.assertEqual([len(g) for g in groups], [16, 11, 10])
        self.assertEqual(order, list(reversed(range(37))))
        self.assertEqual([i for _, idx in parts for i in idx], sum(groups, []))
        for g, start in zip(groups, (0, 16, 27), strict=True):
            self.assertEqual(g, sorted(order[start : start + len(g)], key=lengths.__getitem__))
        self.assertNotEqual(sum(groups, []), order)
        left, right = random.Random(13), random.Random(13)
        a = plain.update(samples, 0.25, left)
        b = sorted_model.update(samples, 0.25, right)
        self.assertEqual(left.getstate(), right.getstate())
        for x, y in zip(a, b, strict=True):
            self.assertEqual(x["policy_steps"], 6)
            for key in ("samples", "policy_loss", "kl", "value_loss", "entropy", "dynamic_loss", "grad_norm"):
                self.assertAlmostEqual(x[key], y[key], delta=2e-5)
        for x, y in zip(
            plain.public_params + plain.critic_params,
            sorted_model.public_params + sorted_model.critic_params,
            strict=True,
        ):
            torch.testing.assert_close(x, y, atol=2e-5, rtol=1e-5)

    def test_cohort_pinned_across_rounds_and_resume(self):
        cfg = small(history=0.9, freeze_every=2, compact=True)
        with patch("sys.stdout", io.StringIO()), patch("sgs.env.DUEL_DECISION_LIMIT", 2):
            w = Worker(cfg, self.folder, "cpu", cohort_rounds=4, sort_micro_batches=True, micro_batch=8)
            w.run(2)
            resume = Worker(cfg, self.folder, "cpu", resume=True, micro_batch=8)
            self.assertTrue(resume.learner.sort_micro_batches)
            c = resume.collector
            self.assertEqual((c.cohort_rounds, c.cohort_left, c.drawn), (4, 2, 0))
            with patch.object(resume.league, "sample", return_value=2) as draw:
                resume.run(3)
                self.assertEqual(draw.call_count, 1)
            self.assertEqual([r["cohort_version"] for r in rows(self.folder)], [0, 0, 0, 0, 2])
            self.assertEqual([r["cohort_left"] for r in rows(self.folder)], [3, 2, 1, 0, 3])
            c.opponents = [None] * cfg.tables
            self.assertIn(2, c.pinned)
            c.set_cohort_rounds(1)
            self.assertEqual(c.pinned, set())
            self.assertNotIn("cohort", c.state_dict())
            reset = Worker(cfg, self.folder, "cpu", resume=True, cohort_rounds=1, sort_micro_batches=False)
            self.assertFalse(reset.learner.sort_micro_batches)
            self.assertIsNone(reset.collector.drawn)
            self.assertEqual(reset.collector.cohort_rounds, 1)

    def test_compile_default_for_new_managed_and_resumed_jobs(self):
        with patch("sgs_rl.train.find_spec", return_value=object()):
            for flags in ([], ["--resume"], ["--resume", "--lease", "5"]):
                args, _ = options(["test", *flags])
                self.assertTrue(use_compile_ppo("cuda:0", args.compile_ppo))
                self.assertFalse(use_compile_ppo("cpu", args.compile_ppo))
            args, _ = options(["test", "--resume", "--no-compile-ppo"])
            self.assertFalse(use_compile_ppo("cuda", args.compile_ppo))
        with patch("sgs_rl.train.find_spec", return_value=None):
            self.assertFalse(use_compile_ppo("cuda"))
            self.assertTrue(use_compile_ppo("cuda", True))

    def test_compile_cache_limit_preserves_attention_and_gradients(self):
        import torch._dynamo as dynamo

        learner = Learner(small(compact=True, typed_mixers=True), "cpu")
        compile_fn = torch.compile
        with patch("torch.compile", side_effect=lambda f, **kw: compile_fn(f, backend="eager", **kw)):
            learner.compile_ppo()
        # Both backbones share _attend. Force a guard miss by changing the
        # sequence length from one (specialized) to eight, with a single slot.
        dynamo.reset()
        self.addCleanup(dynamo.reset)
        with dynamo.config.patch(cache_size_limit=1):
            for body in (learner.critic.body, learner.actor.body):
                for length in (1, 8, 9):
                    x = torch.randn(2, length, 64, requires_grad=True)
                    meta = torch.zeros(2, length, 8, dtype=torch.int32)
                    valid = torch.ones(2, length, dtype=torch.bool)
                    ref = body._attend(x, meta, valid)
                    out = body.attend(x, meta, valid)
                    torch.testing.assert_close(out, ref)
                    inputs = (x, body.blocks[0].bias, body.norm.weight)
                    grad = torch.randn_like(out)
                    torch.testing.assert_close(
                        torch.autograd.grad(out, inputs, grad), torch.autograd.grad(ref, inputs, grad)
                    )

    def test_compile_only_used_during_ppo_and_not_in_checkpoint(self):
        cfg = small(compact=True, typed_mixers=True)
        self.assertTrue(options(["test", "--resume", "--compile-ppo"])[0].compile_ppo)
        with patch("torch.compile", side_effect=lambda f, **kw: unittest.mock.Mock(wraps=f)) as compile_fn:
            w = Worker(cfg, self.folder, "cpu", compile_ppo=True)
        self.assertEqual(compile_fn.call_count, 2)
        calls = [w.learner.actor.body.compiled_attend, w.learner.critic.body.compiled_attend]
        w.collector.collect(cfg.levels[0])
        for call in calls:
            call.assert_not_called()
        with patch("sys.stdout", io.StringIO()):
            w.run(1)
        counts = [call.call_count for call in calls]
        self.assertTrue(all(counts))
        w.collector.collect(cfg.levels[0])
        self.assertEqual(counts, [call.call_count for call in calls])
        restored = Worker(cfg, self.folder, "cpu", resume=True)
        self.assertIsNone(restored.learner.actor.body.compiled_attend)
        self.assertIsNone(restored.learner.critic.body.compiled_attend)
        for a, b in zip(
            w.learner.public_params + w.learner.critic_params,
            restored.learner.public_params + restored.learner.critic_params,
            strict=True,
        ):
            self.assertTrue(torch.equal(a, b))

    def test_nonfinite_update_cannot_step_either_optimizer(self):
        cfg = small(compact=True, batch=64)
        model = Learner(cfg, "cpu", micro_batch=12, prefetch=True)
        league = League(model, self.folder)
        league.freeze(0, set())
        samples, _ = Collector(model, league, random.Random(3), 3).collect(3)
        samples[0].old_logp = float("nan")
        with self.assertRaises(FloatingPointError):
            model.update(samples, 0.2, random.Random(4))
        self.assertFalse(model.actor_opt.state)
        self.assertFalse(model.critic_opt.state)

    def test_declining_legacy_resume_does_not_mark_the_run_failed(self):
        run = self.folder / "prior"
        run.mkdir()
        (run / "pause").touch()
        (run / "state.pt").touch()
        dump(run / "settings.json", self.cfg.model_dump(mode="json"))
        before = {"train_schema": "sgs-ppo-pfsp-1", "status": "paused", "checkpoint": 2}
        dump(run / "live.json", before)
        with patch("sgs_rl.train.RUNS", self.folder), self.assertRaisesRegex(ValueError, "--warm-start"):
            main(["prior", "--resume", "--device", "cpu"])
        self.assertTrue((run / "pause").exists())
        self.assertEqual(read(run / "live.json"), before)

    def test_ppo_step_resume_action_path_and_random_streams(self):
        learner = Learner(self.cfg, "cpu", micro_batch=8)
        league = League(learner, self.folder)
        league.freeze(0, set())
        rng = random.Random(77)
        collector = Collector(learner, league, rng, 3)
        before = learner.actor.query.weight.clone()
        cv = learner.critic.value.linear.weight.clone()
        samples, result = collector.collect(3)
        self.assertGreaterEqual(len(samples), self.cfg.budget)
        self.assertTrue(all(len(x.view.actions) > 1 for x in samples))
        scores = learner.update(samples, 0.1, rng)
        self.assertEqual(sum(x["samples"] for x in scores), result["samples"])
        self.assertTrue(all(math.isfinite(x["value_loss"]) for x in scores if x["samples"]))
        self.assertFalse(torch.equal(before, learner.actor.query.weight))
        self.assertFalse(torch.equal(cv, learner.critic.value.linear.weight))
        self.assertTrue(torch.equal(learner.actor.body.encoder.words.weight[0], torch.zeros(64)))
        league.freeze(1, collector.pinned)
        path = self.folder / "state.pt"
        commit(path, learner, league, collector, {"course": {"hp": 3}})
        digest = collector.boards.digest()
        window = collector.boards.env.recent_public_events(collector.slots)
        expected, _ = collector.collect(3)
        learner.update(expected, 0.2, rng)
        resumed = Learner(self.cfg, "cpu", micro_batch=8)
        league2 = League(resumed, self.folder)
        rng2 = random.Random(999)
        fresh, _ = restore(path, resumed, league2, rng2)
        self.assertEqual(digest, fresh.boards.digest())
        self.assertEqual(window, fresh.boards.env.recent_public_events(fresh.slots))
        actual, _ = fresh.collect(3)
        self.assertEqual([d.action for d in expected], [d.action for d in actual])
        np.testing.assert_array_equal([d.target for d in expected], [d.target for d in actual])
        resumed.update(actual, 0.2, rng2)
        for name, p in learner.actor.state_dict().items():
            torch.testing.assert_close(p, resumed.actor.state_dict()[name], atol=0, rtol=0)
        self.assertEqual(collector.boards.digest(), fresh.boards.digest())

    def test_historical_opponents_untrained_and_pool_bounded(self):
        cfg = small(history=0.9, pool_size=8)
        learner = Learner(cfg, "cpu")
        league = League(learner, self.folder)
        league.freeze(0, set())
        collector = Collector(learner, league, random.Random(1), 3)
        collector.opponents = [(0, 1)] * cfg.tables
        deal = collector.deal

        def historical(i):
            spec = deal(i)
            collector.opponents[i] = (0, 1)
            return spec

        with patch.object(collector, "deal", side_effect=historical):
            samples, report = collector.collect(3)
        self.assertEqual(report["opponents"], [0])
        self.assertGreater(report["inference_positions"], len(samples))
        self.assertTrue(all(d.seat == 0 for d in samples))
        self.assertTrue(all(not p.requires_grad for p in league.opponent(0).parameters()))
        for v in range(1, 12):
            league.freeze(v, {1})
        self.assertEqual(len(league.records), 8)
        self.assertTrue({0, 1, 11}.issubset(league.records))
        league.committed()
        self.assertEqual(len(list(league.directory.glob("*.pt"))), 8)

    def test_anchor_requires_consecutive_reliable_scores_and_inherits_elo(self):
        learner = Learner(self.cfg, "cpu")
        league = League(learner, self.folder)
        league.freeze(0, set())
        league.elo = 1090.0
        course = {"anchor": 0}

        def score(v, rate=0.9, cut=0, level=False):
            record = dict(
                candidate=v,
                anchor=league.anchor,
                pairs=256,
                win_rate=rate,
                forward=dict(games=256, cutoffs=0),
                reverse=dict(games=256 - cut, cutoffs=cut),
                promoted=level,
                demoted=False,
            )
            league.advance_anchor(course, record, set())
            return record

        self.assertNotIn("next_anchor", score(50))
        self.assertNotIn("next_anchor", score(100, cut=13))
        self.assertNotIn("next_anchor", score(150))
        self.assertNotIn("next_anchor", score(200, rate=0.6))
        self.assertNotIn("next_anchor", score(250, rate=0.65))
        self.assertNotIn("next_anchor", score(300, level=True))
        self.assertNotIn("next_anchor", score(350))
        final = score(400)
        self.assertEqual(
            (final["anchor"], final["next_anchor"], course["anchor"], league.anchor), (0, 400, 400, 400)
        )
        self.assertEqual(course["anchor_streak"], 0)
        self.assertEqual(league.records[400].elo, 1090.0)
        self.assertAlmostEqual(sum(x["probability"] for x in league.sampling_report()), 1.0)
        self.assertTrue(league.path(400).exists())
        learner.cfg = small(anchor_streak=0)
        for v in (450, 500, 550):
            self.assertNotIn("next_anchor", score(v, 1.0))

    def test_adamw_only_decays_linear_and_prefetch_preserves_updates(self):
        cfg = small(epochs=2)
        torch.manual_seed(8)
        plain = Learner(cfg, "cpu", micro_batch=5, prefetch=False)
        torch.manual_seed(8)
        ahead = Learner(cfg, "cpu", micro_batch=5, prefetch=True)
        for opt, nets in ((plain.actor_opt, (plain.actor, plain.aux)), (plain.critic_opt, (plain.critic,))):
            actual = {id(p): group["weight_decay"] for group in opt.param_groups for p in group["params"]}
            expected = {
                id(layer.weight)
                for net in nets
                for layer in net.modules()
                if isinstance(layer, torch.nn.Linear)
            }
            self.assertEqual(set(actual), {id(p) for net in nets for p in net.parameters()})
            self.assertEqual({key for key, val in actual.items() if val}, expected)
            self.assertEqual(set(actual.values()), {0.0, 0.01})
        league = League(plain, self.folder)
        league.freeze(0, set())
        samples, _ = Collector(plain, league, random.Random(3), 3).collect(3)
        a = plain.update(samples, 0.4, random.Random(4))
        b = ahead.update(samples, 0.4, random.Random(4))
        self.assertEqual(a, b)
        for x, y in zip(
            plain.public_params + plain.critic_params, ahead.public_params + ahead.critic_params, strict=True
        ):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_duel_cutoff_uses_successor_not_draw(self):
        cfg = small(history=0.0)
        learner = Learner(cfg, "cpu")
        league = League(learner, self.folder)
        collector = Collector(learner, league, random.Random(2), 3)
        bootstrap = learner.bootstrap

        def known_value(visible, hidden):
            estimates = bootstrap(visible, hidden)
            self.assertTrue(np.isfinite(estimates).all())
            return [0.4] * len(estimates)

        with (
            patch("sgs.env.DUEL_DECISION_LIMIT", 1),
            patch.object(learner, "bootstrap", side_effect=known_value) as calls,
        ):
            samples, report = collector.collect(3)
        self.assertGreater(calls.call_count, 0)
        self.assertEqual(report["cutoffs"], len(samples))
        self.assertEqual(report["games"], 0)
        self.assertEqual(report["terminal_samples"], 0)
        for d in samples:
            self.assertIsNone(d.outcome)
            self.assertEqual(d.dynamics[-1], -1)
            self.assertAlmostEqual(abs(d.target), 0.4 * cfg.gamma)

    def test_warm_start_and_resume_have_distinct_state(self):
        worker = Worker(self.cfg, self.folder, "cpu")
        with patch("sys.stdout", io.StringIO()):
            worker.run(1)
        learner = Learner(small(lr=0.0003), "cpu")
        fresh_critic = learner.critic.value.linear.weight.clone()
        load_initial(learner, self.folder / "policy.pt")
        self.assertTrue(torch.equal(learner.actor.query.weight, worker.learner.actor.query.weight))
        self.assertTrue(torch.equal(learner.critic.value.linear.weight, fresh_critic))
        load_initial(learner, self.folder / "state.pt")
        self.assertTrue(
            torch.equal(learner.critic.value.linear.weight, worker.learner.critic.value.linear.weight)
        )
        self.assertFalse(learner.actor_opt.state)
        self.assertFalse(learner.critic_opt.state)
        with self.assertRaisesRegex(ValueError, "warm-start"):
            restore(self.folder / "state.pt", learner, League(learner, self.folder), random.Random())

    def test_table_and_battle_pin_the_same_rolling_actor(self):
        from threading import Event

        from fastapi import HTTPException
        from sgs import published, server
        from sgs.battle import Battle, simulate
        from sgs.config import SCHEMA, TRAIN_SCHEMA
        from sgs.table_policy import load_pair

        cfg = small(hero="blank4", rival="blank4", compact=True, typed_mixers=True)
        run = self.folder / "typed"
        run.mkdir()
        dump(run / "settings.json", cfg.model_dump(mode="json"))
        dump(run / "live.json", dict(schema=SCHEMA, train_schema=TRAIN_SCHEMA, checkpoint=7))
        league = League(Learner(cfg, "cpu"), run)
        # policy.pt can advance before the trainer publishes live.json.
        torch.save(league.package(8), run / "policy.pt")
        options = dict(seed=42, hero="blank4", rival="blank4", run="typed@4", opponent="typed@7")
        with (
            patch("sgs.published.RUNS", self.folder),
            patch.dict("os.environ", SGS_LOCAL_MODELS="1"),
            patch("sgs.published.handle", wraps=published.handle) as handle,
        ):
            game = server.new(server.Match(**options, watch=True))
            self.assertEqual(handle.call_count, 1)
            self.assertEqual(game["versions"], [8, 8])
            self.assertIs(server.table.models[0], server.table.models[1])
            self.assertAlmostEqual(sum(c["probability"] for c in game["choices"]), 1)
            torch.save(league.package(9), run / "policy.pt")
            self.assertEqual(server.step(-1, game["index"])["versions"], [8, 8])
            updates = {}
            simulate(Battle(**options, games=2), Event(), updates.update)
            self.assertEqual(updates["versions"], [9, 9])
            self.assertEqual(updates["groups"][0]["finished"], 2)
            with self.assertRaises(HTTPException):
                load_pair("typed@10")
            with self.assertRaises(HTTPException):
                load_pair("typed~4-0@8")

    def test_old_publisher_refreshes_only_the_requested_experiment(self):
        from fastapi import HTTPException
        from sgs.table_policy import load_pair

        buf = io.BytesIO()
        torch.save(League(Learner(self.cfg, "cpu"), self.folder).package(12), buf)
        catalog = dict(models=[dict(id="other@99"), dict(id="demo~4-0@8"), dict(id="demo@11")])
        with patch("sgs.jobs.dispatch", side_effect=[b"", catalog, buf.getvalue()]) as rpc:
            _, models = load_pair("demo@2")
            self.assertEqual(models[0].version, 12)
            self.assertEqual(rpc.call_args.args[0]["id"], "demo@11")
        with patch("sgs.jobs.dispatch", side_effect=[b"", catalog]):
            with self.assertRaises(HTTPException):
                load_pair("missing@1")
        with patch("sgs.jobs.dispatch", return_value=buf.getvalue()):
            with self.assertRaises(HTTPException):
                load_pair("demo~4-0@11")

    def test_live_status_policy_table_and_pause(self):
        from sgs import server
        from sgs.jobs import dispatch
        from sgs.table_policy import load_pair

        cfg = small(hero_pool=tuple(ROSTER), rival="wuluxun", deck="standard")
        run = self.folder / "smoke"
        run.mkdir()
        dump(run / "settings.json", cfg.model_dump(mode="json"))
        worker = Worker(cfg, run, "cpu")
        with patch("sys.stdout", io.StringIO()):
            worker.run(1)
        live = read(run / "live.json")
        self.assertEqual(live["status"], "paused")
        self.assertEqual(live["checkpoint"], 1)
        self.assertEqual(len(rows(run)), 1)
        resume = Worker(cfg, run, "cpu", resume=True)
        (run / "pause").touch()
        resume.run(1)
        self.assertEqual(len(rows(run)), 1)
        with (
            patch("sgs.published.RUNS", self.folder),
            patch("sgs.control.RUNS", self.folder),
            patch.dict("os.environ", SGS_LOCAL_MODELS="1"),
            patch("sgs.jobs.subprocess.run", side_effect=AssertionError("unexpected relay")),
        ):
            monitor = dispatch({"op": "status"})
            self.assertTrue(monitor["local"])
            self.assertFalse(monitor["can_resume"])
            self.assertEqual(monitor["live"]["status"], "paused")
            self.assertEqual(monitor["rows"][0]["version"], 1)
            for op in ("start", "pause", "resume"):
                with self.assertRaisesRegex(ValueError, "本地模式"):
                    dispatch({"op": op, "name": "smoke"})
            self.assertFalse(training_active(run))
            with run_lock(run):
                self.assertTrue(training_active(run))
                worker.live("collect")
                self.assertEqual(dispatch({"op": "status"})["active"], "smoke")
            self.assertEqual(dispatch({"op": "status"})["live"]["status"], "failed")
            worker.live("idle", "paused")
            item = dispatch({"op": "models"})["models"][0]
            self.assertEqual(item["id"], "smoke@1")
            self.assertEqual(item["heroes"], list(ROSTER))
            roles, models = load_pair(item["id"])
            self.assertEqual(roles, (cfg.hero, cfg.rival))
            self.assertIs(models[0], models[1])
            state = server.new(
                server.Match(
                    seed=42,
                    watch=True,
                    hero="shenganning",
                    rival="wuzhugeliang",
                    run=item["id"],
                    opponent=item["id"],
                )
            )
            self.assertAlmostEqual(sum(x["probability"] for x in state["choices"]), 1.0)
            self.assertTrue(0 <= state["estimate"]["score"] <= 1)
            manual = server.new(
                server.Match(seed=42, hero="shenganning", rival="wuzhugeliang", opponent=item["id"])
            )
            self.assertIsNone(manual["estimate"])
        with patch.object(
            worker.learner.critic, "forward", side_effect=AssertionError("evaluation ran critic")
        ):
            finished = []
            report = evaluate(worker.learner, worker.league, 3, 1, finished.append)
            self.assertEqual(finished[-1], cfg.eval_pairs * 2)
            self.assertEqual(sorted(finished), finished)
            self.assertEqual(report["games"] + report["cutoffs"], 2 * cfg.eval_pairs)
            for key in ("games", "wins", "losses", "draws", "cutoffs"):
                self.assertEqual(report[key], sum(x[key] for x in report["by_matchup"]))

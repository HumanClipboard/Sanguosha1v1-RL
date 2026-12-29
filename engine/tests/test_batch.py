import unittest
import random
from unittest.mock import Mock
from sgs._native import Arena
from sgs.env import Boards
from sgs.replay import digest, replay


class Batch(unittest.TestCase):
    def test_duel_limits(self):
        for turn, decisions, result, expected in [
            (101, 2048, -1, -1),
            (10000, 99999, -1, -1),
            (10001, 99999, -1, 3),
            (10000, 100000, -1, 3),
            (10001, 100000, 0, 0),
        ]:
            with self.subTest(turn=turn, decisions=decisions, result=result):
                boards = Boards([(1, 0, 4, "sunquan", "yingzi4")])
                boards.paths[0].extend([0] * (decisions - 1))
                boards.env = Mock()
                boards.env.advance_with_public.return_value = [(0, result, 1, turn, [0, 0])]
                self.assertEqual(boards.advance([0], [0])[0][1], expected)

    def test_batch(self):
        rng = random.Random(4)
        specs = [(i, i % 2, 10000) for i in range(64)]
        env = Arena(specs)
        logs = [[] for _ in specs]
        before = digest(env)
        with self.assertRaises(ValueError):
            env.step([0] * 63 + [999])
        self.assertEqual(before, digest(env))
        for _ in range(5000):
            status = env.status()
            if all(s[-1] >= 0 for s in status):
                break
            actions = [rng.randrange(s[1] or 1) for s in status]
            for log, action, s in zip(logs, actions, status):
                if s[-1] < 0:
                    log.append(action)
            env.step(actions)
        self.assertTrue(all(s[-1] >= 0 for s in env.status()))
        self.assertGreater(len(env.observe()), 0)
        for i, spec in enumerate(specs):
            replay(dict(version=1, spec=spec, actions=logs[i], digest=digest(env, i)))
        env.reset(0, specs[0])
        self.assertEqual(before, digest(env))

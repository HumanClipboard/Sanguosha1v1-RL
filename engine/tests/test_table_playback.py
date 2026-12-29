import unittest
from unittest.mock import patch

from fastapi import HTTPException
from fastapi.testclient import TestClient

from sgs import server
from sgs.replay import digest


class TablePlayback(unittest.TestCase):
    def test_batch_matches_single_steps_and_replay(self):
        for hero, seat in (("sunjian", 0), ("shenganning", 1)):
            match = server.Match(seed=42, hp=8, hero=hero, seat=seat, watch=True)
            state = server.new(match)
            events = []
            while state["result"] < 0:
                state = server.step(-1, state["index"])
                events.extend(state["events"])
            actions = server.table.actions.copy()
            expected = digest(server.table.env, version=3)
            for replay in (False, True):
                state = server.review() if replay else server.new(match)
                received = []
                while state["result"] < 0:
                    start = state["index"]
                    state = server.step(-1, start, 69)
                    self.assertTrue(start < state["index"] <= start + 69)
                    received.extend(state["events"])
                self.assertEqual(received, events)
                self.assertEqual(state["index"], len(actions))
                self.assertEqual(digest(server.table.env, version=3), expected)
                if not replay:
                    self.assertEqual(server.table.actions, actions)
                with self.assertRaises(HTTPException):
                    server.step(-1, state["index"], 69)
            position = len(actions) // 2
            server.seek(position)
            self.assertEqual(server.step(-1, position)["index"], position + 1)

    def test_stops_before_manual_decision(self):
        match = server.Match(seed=42, hp=10000)
        server.new(match)
        expected = server.step(1, 0)
        while expected["ai"] and expected["result"] < 0:
            expected = server.step(-1, expected["index"])
        server.new(match)
        with patch("sgs.server.monotonic", return_value=0):
            state = server.step(1, 0, 512)
        self.assertFalse(state["ai"])
        self.assertEqual(state["index"], expected["index"])
        self.assertEqual(state["choices"], expected["choices"])
        with self.assertRaises(HTTPException):
            server.step(-1, state["index"], 512)

    def test_http_limits_revision_and_time_slice(self):
        client = TestClient(server.app)
        server.new(server.Match(seed=42, hp=10000, watch=True))
        url = "/api/step?index=-1&revision=0"
        for count in (0, 513):
            self.assertEqual(client.post(f"{url}&count={count}").status_code, 422)
        with patch("sgs.server.monotonic", side_effect=[0, 0.01, 0.11]):
            response = client.post(url + "&count=100")
        self.assertEqual(response.json()["index"], 2)
        self.assertEqual(client.post(url + "&count=100").status_code, 409)
        self.assertEqual(server.table.index, 2)

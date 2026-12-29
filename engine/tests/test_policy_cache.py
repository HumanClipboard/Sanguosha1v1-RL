import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from fastapi import HTTPException
from fastapi.testclient import TestClient
from sgs import policy_cache, server, table_policy


def entry(version, run="duel"):
    return {
        "id": f"{run}@{version}",
        "name": run,
        "hero": "sunquan",
        "rival": "yingzi4",
        "version": version,
    }


def restore(data, version):
    actual = int(data)
    if version is not None and actual != version:
        raise ValueError("wrong version")
    actor = SimpleNamespace(version=actual, heroes=())
    return ("sunquan", "yingzi4"), (actor, actor)


class LocalPolicy(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(policy_cache, "CACHE", self.folder))
        self.enterContext(patch.dict(os.environ, SGS_RL_4090="1", SGS_LOCAL_MODELS="0"))
        self.enterContext(patch("sgs_rl.policy.load_pair", side_effect=restore))
        table_policy.clear_cache()
        self.addCleanup(table_policy.clear_cache)
        self.client = TestClient(server.app, headers={"X-SGS-Studio": "1"})
        self.rpc = self.enterContext(patch("sgs.jobs.dispatch"))

    def sync(self, listed, data):
        self.rpc.side_effect = [{"models": [entry(listed), entry(1, "other")]}, data]
        response = self.client.get("/api/models?refresh=true")
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_offline_reopen_refresh_and_snapshot_pinning(self):
        # A checkpoint can advance while transferring the file.
        models = self.sync(9, b"10")["models"]
        self.assertEqual(models[0], dict(entry(10), local=True))
        self.assertNotIn("local", models[1])
        table_policy.clear_cache()
        self.rpc.side_effect = AssertionError("unexpected network call")
        self.assertEqual(self.client.get("/api/models").json()["models"], models)
        args = {
            "hero": "sunquan",
            "rival": "yingzi4",
            "run": "duel@10",
            "opponent": "duel@10",
            "seed": 42,
        }
        seated = table_policy.select_models(server.Match(**args, watch=True))
        tested = table_policy.select_models(server.Battle(**args))
        self.assertIs(seated[0], tested[1])
        self.assertEqual(seated[0].version, 10)
        self.sync(11, b"11")
        self.assertEqual(len(list(self.folder.glob("*.pt"))), 1)
        self.assertEqual(table_policy.load_pair("duel@10")[1][0].version, 11)
        self.assertEqual(seated[0].version, 10)
        for key in ("other@10", "duel@12", "duel~4-0@9"):
            self.assertIsNone(policy_cache.resolve(key))

    def test_bad_download_or_connection_keeps_previous_version(self):
        self.sync(10, b"10")
        for listed, data in [(11, b"broken"), (11, b"9"), (9, b"9"), (11, b"")]:
            result = self.sync(listed, data)
            self.assertIn("warning", result)
            self.assertEqual(result["models"][0]["version"], 10)
        self.rpc.side_effect = HTTPException(502, "offline")
        self.assertIn("warning", self.client.get("/api/models?refresh=true").json())
        self.assertEqual(policy_cache.policy(policy_cache.resolve("duel@10")), b"10")
        self.assertEqual(len(list(self.folder.glob("*.pt"))), 1)

    def test_unchanged_policy_is_not_downloaded_again(self):
        self.sync(10, b"10")
        rpc = Mock(return_value={"models": [entry(10)]})
        self.assertTrue(policy_cache.catalog(rpc, refresh=True)["models"][0]["local"])
        rpc.assert_called_once_with({"op": "models"})
        with patch("sgs.policy_cache.REFRESH_SECONDS", -1):
            self.assertTrue(policy_cache.catalog(rpc)["stale"])
        with patch.dict(os.environ, SGS_LOCAL_MODELS="1"):
            self.assertIsNone(policy_cache.resolve("duel@10"))
            self.assertEqual(policy_cache.catalog(rpc), {"models": [entry(10)]})

    def test_failed_catalog_write_preserves_only_previous_actor(self):
        self.sync(10, b"10")
        with patch("sgs.policy_cache.dump", side_effect=OSError("full")):
            self.assertIn("warning", self.sync(11, b"11"))
        self.assertEqual(policy_cache.policy(policy_cache.resolve("duel@10")), b"10")
        self.assertEqual(len(list(self.folder.glob("*.pt"))), 1)

    def test_corruption_detected_and_repaired(self):
        self.sync(10, b"10")
        table_policy.clear_cache()
        next(self.folder.glob("*.pt")).write_bytes(b"20")
        with self.assertRaises(HTTPException):
            table_policy.load_pair("duel@10")
        self.assertNotIn("warning", self.sync(10, b"10"))
        self.assertEqual(table_policy.load_pair("duel@10")[1][0].version, 10)

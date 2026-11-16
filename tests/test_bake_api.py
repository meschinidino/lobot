"""Unit tests: bake routes (POST/GET /api/bake). No weights.

The bake functions and the tokenizer load are mocked. The route
must find the trait patch, pass its direction and model to the
right bake, refuse bad modes and busy state, and list baked
copies from their bake.json records.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model_lobotomy import create_job, patch as patch_mod, server  # noqa: E402
from model_lobotomy.routers import bake as bake_route  # noqa: E402

JOB = "pirate-0-20260101-000000-000"


def write_job(jobs_dir: Path, job_id: str, with_patch=True):
    job_dir = jobs_dir / job_id
    trait_dir = job_dir / "trait"
    trait_dir.mkdir(parents=True)
    (job_dir / "job.json").write_text(json.dumps(
        {"id": job_id, "trait": "pirate", "status": "done"}))
    if with_patch:
        patch_mod.save_patch(
            trait_dir / "knob.lobot", direction=torch.ones(8),
            layer=14, dose=0.5, trait="pirate", recipe={},
            report_card={}, guard={},
            fingerprint={"model_id": "meta-llama/Llama-3.2-3B-Instruct"},
            scale=2.0)
    return job_dir


class BakeRoutesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.jobs_dir = Path(self.tmp.name) / "jobs"
        self.jobs_dir.mkdir()
        server.STATE.runner = create_job.CreateRunner(
            jobs_dir=self.jobs_dir)
        self.addCleanup(setattr, server.STATE, "runner", None)
        self.baked_root = Path(self.tmp.name) / "baked"
        root_patch = mock.patch.object(
            bake_route.bake_mod, "default_baked_root",
            return_value=self.baked_root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        tok_patch = mock.patch.object(
            bake_route.steer, "load_tokenizer", return_value=object())
        tok_patch.start()
        self.addCleanup(tok_patch.stop)
        self.client = TestClient(server.api)
        write_job(self.jobs_dir, JOB)

    def test_list_empty_then_one(self):
        r = self.client.get("/api/bake")
        self.assertEqual(r.json(), {"baked": []})
        d = self.baked_root / "x-bake-delete-1"
        d.mkdir(parents=True)
        (d / "bake.json").write_text(json.dumps(
            {"kind": "baked-ablation", "trait": "pirate"}))
        r = self.client.get("/api/bake")
        got = r.json()["baked"]
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["bake_id"], "x-bake-delete-1")
        self.assertEqual(got[0]["trait"], "pirate")

    def test_bake_delete_calls_ablation(self):
        rec = {"kind": "baked-ablation", "matrices": 57}
        with mock.patch.object(bake_route.bake_mod, "bake_ablation_copy",
                               return_value=dict(rec)) as fn:
            r = self.client.post("/api/bake", json={"trait_id": JOB})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["mode"], "delete")
        self.assertIn("bake-delete", d["bake_id"])
        self.assertTrue(d["path"].endswith(d["bake_id"]))
        args, kwargs = fn.call_args
        self.assertEqual(args[0], "meta-llama/Llama-3.2-3B-Instruct")
        self.assertEqual(kwargs["trait"], "pirate")

    def test_bake_add_uses_signed_strength(self):
        rec = {"kind": "baked-add", "layer": 14, "strength": 1.0}
        with mock.patch.object(bake_route.bake_mod, "bake_add_copy",
                               return_value=dict(rec)) as fn:
            r = self.client.post("/api/bake", json={
                "trait_id": JOB, "mode": "add"})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["mode"], "add")
        _, kwargs = fn.call_args
        self.assertEqual(kwargs["layer"], 14)
        self.assertAlmostEqual(kwargs["strength"], 1.0)

    def test_bad_mode_400_and_unknown_404(self):
        r = self.client.post("/api/bake", json={
            "trait_id": JOB, "mode": "sideways"})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/bake", json={
            "trait_id": "missing-0", "mode": "delete"})
        self.assertEqual(r.status_code, 404)

    def test_no_patch_422(self):
        write_job(self.jobs_dir, "nopatch-0-20260101-000000-000",
                  with_patch=False)
        r = self.client.post("/api/bake", json={
            "trait_id": "nopatch-0-20260101-000000-000"})
        self.assertEqual(r.status_code, 422)

    def test_bake_refusal_route(self):
        rec = {"kind": "baked-refusal-layers", "matrices": 57}
        with mock.patch.object(bake_route.refusal_mod,
                               "bake_refusal_copy",
                               return_value=dict(rec)) as fn:
            r = self.client.post("/api/bake/refusal", json={
                "model_id": "meta-llama/Llama-3.2-3B-Instruct"})
        self.assertEqual(r.status_code, 200, r.text)
        d = r.json()
        self.assertEqual(d["mode"], "refusal")
        self.assertTrue(d["bake_id"].startswith("refusal-"))
        args, _ = fn.call_args
        self.assertEqual(args[0], "meta-llama/Llama-3.2-3B-Instruct")

    def test_busy_409_and_no_model_503(self):
        server.STATE.install_lock.acquire()
        try:
            r = self.client.post("/api/bake", json={"trait_id": JOB})
        finally:
            server.STATE.install_lock.release()
        self.assertEqual(r.status_code, 409)
        with mock.patch.object(server.STATE, "no_model", True):
            r = self.client.post("/api/bake", json={"trait_id": JOB})
        self.assertEqual(r.status_code, 503)


if __name__ == "__main__":
    unittest.main()

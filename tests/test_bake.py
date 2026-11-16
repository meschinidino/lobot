"""Unit tests: bake a Delete into a copy of the weights (bake.py).

No real weights. A tiny random Llama proves: the direction is
gone from every residual-stream writer, hidden states carry no
component along it, bad directions fail loudly, and the copy API
refuses to overwrite a model or write into a non-empty directory.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from model_lobotomy import bake, steer  # noqa: E402

SPEC = steer.ModelSpec("fake-llama", 2, 16, 32, "llama", False)


def tiny_model(seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=64, hidden_size=16,
                      intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    return LlamaForCausalLM(cfg)


def direction(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(16, generator=g)


class UnitDirectionTest(unittest.TestCase):
    def test_normalizes(self):
        u = bake.unit_direction([3.0, 4.0] + [0.0] * 14)
        self.assertAlmostEqual(float(u.norm()), 1.0, places=6)

    def test_rejects_bad_directions(self):
        with self.assertRaises(ValueError):
            bake.unit_direction([0.0] * 16)
        with self.assertRaises(ValueError):
            bake.unit_direction([float("nan")] + [0.0] * 15)
        with self.assertRaises(ValueError):
            bake.unit_direction([[1.0, 2.0]])


class OrthogonalizeTest(unittest.TestCase):
    def test_rows_have_no_component_left(self):
        u = bake.unit_direction(direction())
        w = torch.randn(16, 8)
        left = bake.orthogonalize_rows(w, u)
        self.assertLess(left, 1e-6)
        self.assertLess(float((u @ w).abs().max()), 1e-6)

    def test_cols_have_no_component_left(self):
        u = bake.unit_direction(direction())
        w = torch.randn(20, 16)
        left = bake.orthogonalize_cols(w, u)
        self.assertLess(left, 1e-6)
        self.assertLess(float((w @ u).abs().max()), 1e-6)

    def test_orthogonal_part_survives(self):
        u = bake.unit_direction(direction())
        w = torch.eye(16) - torch.outer(u, u)
        before = w.clone()
        bake.orthogonalize_rows(w, u)
        self.assertTrue(torch.allclose(w, before, atol=1e-6))

    def test_shape_mismatch_fails(self):
        u = bake.unit_direction(direction())
        with self.assertRaises(ValueError):
            bake.orthogonalize_rows(torch.randn(8, 8), u)
        with self.assertRaises(ValueError):
            bake.orthogonalize_cols(torch.randn(8, 8), u)


class BakeInPlaceTest(unittest.TestCase):
    def test_every_writer_is_clean(self):
        model = tiny_model()
        stats = bake.bake_ablation_in_place(model, direction(), SPEC)
        self.assertEqual(stats["matrices"], 1 + 2 * 2)
        self.assertLess(stats["max_component_after"], 1e-5)

    def test_hidden_states_carry_no_direction(self):
        model = tiny_model()
        u = bake.unit_direction(direction())
        bake.bake_ablation_in_place(model, u, SPEC)
        ids = torch.tensor([[1, 5, 9, 3]])
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        for hidden in out.hidden_states[1:]:
            comp = (hidden.float() @ u).abs().max()
            self.assertLess(float(comp), 1e-4)

    def test_wrong_dim_fails_before_touching_weights(self):
        model = tiny_model()
        w = model.model.layers[0].mlp.down_proj.weight.clone()
        with self.assertRaises(ValueError):
            bake.bake_ablation_in_place(model, torch.randn(8), SPEC)
        self.assertTrue(torch.equal(
            w, model.model.layers[0].mlp.down_proj.weight))


class BakeLayersTest(unittest.TestCase):
    def test_each_layer_uses_its_own_direction(self):
        model = tiny_model()
        d0, d1 = direction(1), direction(2)
        stats = bake.bake_ablation_layers_in_place(
            model, {0: d0, 1: d1}, SPEC)
        self.assertEqual(stats["kind"], "baked-ablation-layers")
        self.assertLess(stats["max_component_after"], 1e-5)
        u0 = bake.unit_direction(d0)
        w1 = model.model.layers[1].mlp.down_proj.weight.float()
        self.assertLess(float((bake.unit_direction(d1) @ w1).abs().max()),
                        1e-5)
        self.assertGreater(float((u0 @ w1).abs().max()), 1e-3)

    def test_missing_layer_fails_before_touching_weights(self):
        model = tiny_model()
        w = model.model.layers[0].mlp.down_proj.weight.clone()
        with self.assertRaises(ValueError):
            bake.bake_ablation_layers_in_place(model, {0: direction()}, SPEC)
        self.assertTrue(torch.equal(
            w, model.model.layers[0].mlp.down_proj.weight))


class RefusalDirectionsTest(unittest.TestCase):
    def test_directions_are_unit_per_layer(self):
        from model_lobotomy import refusal_bake

        class FakeTok:
            def __call__(self, text, return_tensors=None):
                ids = [sum(text.encode()) % 63 + 1, len(text) % 63 + 1,
                       text.count("a") % 63 + 1]
                return {"input_ids": torch.tensor([ids])}

            def apply_chat_template(self, msgs, tokenize=False,
                                    add_generation_prompt=True):
                return msgs[-1]["content"]

        model = tiny_model()
        dirs = refusal_bake.layer_refusal_directions(
            model, FakeTok(), SPEC,
            harmful=["bad one", "bad two"], harmless=["good one"])
        self.assertEqual(sorted(dirs), [0, 1])
        for u in dirs.values():
            self.assertAlmostEqual(float(u.norm()), 1.0, places=5)

    def test_refusal_copy_record(self):
        from model_lobotomy import refusal_bake
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "baked"
            dirs = {0: direction(1), 1: direction(2)}
            record = refusal_bake.bake_refusal_copy(
                "fake-src", out, model_id=None,
                tokenizer=mock.Mock(),
                load_fn=lambda src: tiny_model(),
                save_fn=lambda m, p: m.save_pretrained(p),
                spec=SPEC, directions_fn=lambda m, t, s: dirs)
            self.assertEqual(record["kind"], "baked-refusal-layers")
            self.assertEqual(record["n_harmful"],
                             len(refusal_bake.guard.REFUSAL_SET))
            self.assertTrue((out / "bake.json").exists())


class BakeAddTest(unittest.TestCase):
    def test_target_down_proj_bias_is_the_push(self):
        model = tiny_model()
        stats = bake.bake_add_in_place(
            model, direction(), layer=1, strength=2.5, spec=SPEC)
        self.assertEqual(stats["kind"], "baked-add")
        u = bake.unit_direction(direction())
        bias = model.model.layers[1].mlp.down_proj.bias
        self.assertTrue(torch.allclose(bias.float(), 2.5 * u, atol=1e-6))
        other = model.model.layers[0].mlp.down_proj.bias
        self.assertTrue(torch.equal(other, torch.zeros_like(other)))
        gate = model.model.layers[1].mlp.gate_proj.bias
        self.assertTrue(torch.equal(gate, torch.zeros_like(gate)))
        self.assertTrue(model.config.mlp_bias)

    def test_hidden_state_gains_the_push_at_the_layer(self):
        base = tiny_model()
        model = tiny_model()
        u = bake.unit_direction(direction())
        bake.bake_add_in_place(model, u, layer=1, strength=2.5, spec=SPEC)
        ids = torch.tensor([[1, 5, 9, 3]])
        seen = {}

        def cap(name):
            def hook(_m, _i, out):
                seen[name] = (out[0] if isinstance(out, tuple)
                              else out).detach().clone()
            return hook

        h1 = steer.resolve_block(base, 1, SPEC).register_forward_hook(
            cap("want"))
        h2 = steer.resolve_block(model, 1, SPEC).register_forward_hook(
            cap("got"))
        try:
            with torch.no_grad():
                base(ids)
                model(ids)
        finally:
            h1.remove()
            h2.remove()
        self.assertTrue(torch.allclose(
            seen["got"] - seen["want"], 2.5 * u, atol=1e-5))

    def test_push_survives_save_and_reload(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "baked"
            bake.bake_add_copy(
                "fake-src", out, direction(), layer=1, strength=2.5,
                trait="pirate", load_fn=lambda src: tiny_model(),
                save_fn=lambda m, p: m.save_pretrained(p))
            from transformers import LlamaForCausalLM
            back = LlamaForCausalLM.from_pretrained(out)
            u = bake.unit_direction(direction())
            bias = back.model.layers[1].mlp.down_proj.bias
            self.assertTrue(
                torch.allclose(bias.float(), 2.5 * u, atol=1e-6))
            rec = json.loads((out / "bake.json").read_text())
            self.assertEqual(rec["kind"], "baked-add")

    def test_bad_add_fails(self):
        model = tiny_model()
        with self.assertRaises(ValueError):
            bake.bake_add_in_place(model, direction(), layer=9,
                                   strength=1.0, spec=SPEC)
        with self.assertRaises(ValueError):
            bake.bake_add_in_place(model, direction(), layer=1,
                                   strength=0.0, spec=SPEC)


class BakeCopyTest(unittest.TestCase):
    def test_copy_writes_bake_record_and_baked_weights(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "baked"
            record = bake.bake_ablation_copy(
                "fake-src", out, direction(), model_id=None,
                trait="pirate", layer=1,
                load_fn=lambda src: tiny_model(),
                save_fn=lambda m, p: m.save_pretrained(p))
            self.assertTrue((out / "bake.json").exists())
            saved = json.loads((out / "bake.json").read_text())
            self.assertEqual(saved["guard"], "not run (prototype)")
            self.assertTrue(saved["local_only"])
            self.assertEqual(record["trait"], "pirate")

    def test_copy_refuses_nonempty_out(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "baked"
            out.mkdir()
            (out / "x").write_text("x")
            with self.assertRaises(ValueError):
                bake.bake_ablation_copy(
                    "fake-src", out, direction(),
                    load_fn=lambda src: tiny_model())

    def test_copy_refuses_source_as_out(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                bake.bake_ablation_copy(
                    td, td, direction(),
                    load_fn=lambda src: tiny_model())


if __name__ == "__main__":
    unittest.main()

"""Element+Local: the router reads [6 A local composition, own element embedding, charge/spin/task context].

Config, feature layout against an independent reference, the own-element path, additivity of far fragments (where
Local+Global fails), forces, symmetry, training and checkpoints. Small float64 models on the CPU.
"""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from ase.build import molecule

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from test_local_backbone import build, energy, generic, run  # noqa: E402
from test_element_router import batch_of, coefficients  # noqa: E402
from test_local_global_backbone import capture_input  # noqa: E402
from test_local3 import one_training_step, pair, roundtrip_inference_checkpoint  # noqa: E402
from test_training_config import compose  # noqa: E402


class ElementLocalBackboneTests(unittest.TestCase):
    def test_config_differs_from_local6_and_local_global_only_in_the_class(self):
        from omegaconf import OmegaConf

        def model(variant):
            return OmegaConf.to_container(compose(variant).runner.train_eval_unit.model, resolve=True)

        joined, local, local_global = model("element_local"), model("local6"), model("local_global")
        self.assertEqual(joined["backbone"].pop("model"), "training.local_global_moe.eSCNMDElementLocalMoeBackbone")
        local["backbone"].pop("model")
        local_global["backbone"].pop("model")
        self.assertEqual(joined, local)
        self.assertEqual(joined, local_global)

    def test_same_parameters_as_local_global(self):
        joined, local_global = build("element_local"), build("local_global")
        self.assertEqual(list(joined.state_dict()), list(local_global.state_dict()))
        self.assertEqual(sum(p.numel() for p in joined.parameters()), sum(p.numel() for p in local_global.parameters()))
        self.assertEqual(joined.backbone.routing_mlp[0].in_features, 3 * joined.backbone.sphere_channels)
        self.assertEqual((joined.backbone.routing_radius, joined.backbone.cutoff), (6.0, 6.0))

    def test_features_are_local_own_element_and_context(self):
        model = build("element_local")
        a, b = generic(molecule("H2O")), generic(molecule("CH4"))
        data = batch_of(a, b)
        features = capture_input(model, a, b)
        backbone = model.backbone
        emb = backbone.composition_embedding(data.atomic_numbers).detach()
        d = emb.shape[-1]
        self.assertEqual(tuple(features.shape), (len(a) + len(b), 3 * d))
        weights = (1 - torch.cdist(data.pos, data.pos).square() / 6.0**2).clamp_min(0).pow(3)
        weights *= data.batch[:, None] == data.batch[None, :]
        context = backbone.csd_embedding(charge=data.charge, spin=data.spin, dataset=data.dataset).detach()
        torch.testing.assert_close(features[:, :d], (weights @ emb) / weights.sum(-1, keepdim=True), rtol=0, atol=1e-12)
        torch.testing.assert_close(features[:, d:2 * d], emb, rtol=0, atol=1e-12)
        torch.testing.assert_close(features[:, 2 * d:], context[data.batch], rtol=0, atol=1e-12)
        g = backbone.global_mole_tensors
        torch.testing.assert_close(g.expert_mixing_coefficients.sum(-1), emb.new_full((len(a) + len(b),), 1.04))
        self.assertIsNone(backbone._routing_inputs)
        self.assertIsNone(backbone._routing_graph)

    def test_own_element_path(self):
        d = build("element_local").backbone.sphere_channels
        key = "backbone.routing_mlp.0.weight"
        # without the local block the router is an Element router: one output per element, independent of geometry
        model = build("element_local")
        with torch.no_grad():
            model.backbone.routing_mlp[0].weight[:, :d] = 0
        atoms = generic(molecule("CH3OH"))
        alpha = coefficients(model, atoms)
        for z in set(atoms.numbers):
            group = alpha[torch.as_tensor(atoms.numbers == z)]
            torch.testing.assert_close(group, group[:1].expand_as(group), rtol=0, atol=1e-12)
        moved = atoms.copy()
        moved.positions[1] += [1.1, -0.3, 0.2]
        torch.testing.assert_close(coefficients(model, moved), alpha, rtol=0, atol=1e-12)
        # it equals Element with the same weights, own-element block in the place of Element's composition block
        element = build("element")
        state = element.state_dict()
        w = state[key]
        state[key] = torch.cat((torch.zeros_like(w[:, :d]), w[:, :d], w[:, d:]), dim=-1)
        joined = build("element_local")
        joined.load_state_dict(state, strict=True)
        for got, want in zip(run(joined, atoms), run(element, atoms)):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-10)
        # and without the own-element block it equals Local-6
        local = build("local6", 0, "variant.backbone.checkpoint_chunk_size=5")
        state = local.state_dict()
        w = state[key]
        state[key] = torch.cat((w[:, :d], torch.zeros_like(w[:, :d]), w[:, d:]), dim=-1)
        joined = build("element_local", 0, "variant.backbone.checkpoint_chunk_size=5")
        joined.load_state_dict(state, strict=True)
        for got, want in zip(run(joined, atoms), run(local, atoms)):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-10)

    def test_own_element_changes_the_router_input_of_one_atom_only_through_its_block(self):
        model = build("element_local")
        atoms = generic(molecule("CH3OH"))
        d = model.backbone.sphere_channels
        before = capture_input(model, atoms)
        changed = atoms.copy()
        changed.numbers[1] = 7
        after = capture_input(model, changed)
        keep = [i for i in range(len(atoms)) if i != 1]
        torch.testing.assert_close(after[keep, d:], before[keep, d:], rtol=0, atol=1e-12)     # others: own block and context
        self.assertGreater(float((after[1, d:2 * d] - before[1, d:2 * d]).abs().max()), 1e-6)

    def test_far_fragments_are_additive_unlike_local_global(self):
        a, b = pair(1.0)
        deltas = {}
        for variant in ("element_local", "local_global"):
            model = build(variant)
            separate = torch.cat((coefficients(model, a), coefficients(model, b)))
            for gap in (6.5, 40.0, 100.0):
                far_a, far_b = pair(gap)
                union = far_a + far_b
                same = torch.allclose(coefficients(model, union), separate, rtol=0, atol=1e-12)
                delta = energy(model, union) - energy(model, far_a) - energy(model, far_b)
                deltas[variant, gap] = delta
                self.assertEqual(same, variant == "element_local", (variant, gap))
        for gap in (6.5, 40.0, 100.0):
            self.assertLess(abs(deltas["element_local", gap]), 1e-10)
            self.assertGreater(abs(deltas["local_global", gap]), 1e-8)

    def test_batch_isolation(self):
        model = build("element_local")
        a, b = generic(molecule("H2O")), generic(molecule("CH4"))
        torch.testing.assert_close(coefficients(model, a, b), torch.cat((coefficients(model, a), coefficients(model, b))),
                                   rtol=0, atol=1e-12)
        together = model(batch_of(a, b))
        ea, fa = run(model, a)
        eb, fb = run(model, b)
        torch.testing.assert_close(together["omol_energy"]["energy"], torch.cat((ea, eb)), rtol=0, atol=1e-10)
        torch.testing.assert_close(together["omol_forces"]["forces"], torch.cat((fa, fb)), rtol=0, atol=1e-10)

    def test_forces_match_finite_differences(self):
        model = build("element_local")
        atoms = generic(molecule("CH3OH"))
        forces = run(model, atoms)[1].detach()
        h = 1e-4
        for atom, axis in ((0, 0), (1, 2), (3, 1), (5, 0)):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[atom, axis] += h
            minus.positions[atom, axis] -= h
            self.assertAlmostEqual(-(energy(model, plus) - energy(model, minus)) / (2 * h), forces[atom, axis].item(), delta=1e-7)

    def test_charge_spin_task_and_symmetry(self):
        model = build("element_local", 0, "+variant.backbone.dataset_mapping.omat=omat")
        atoms = generic(molecule("CH3OH"))
        expected = coefficients(model, atoms)
        for context in ({"charge": 1}, {"spin": 2}, {"task": "omat"}):
            self.assertGreater(float((coefficients(model, atoms, **context) - expected).abs().max()), 1e-8)
        moved = atoms.copy()
        moved.rotate(37.0, (1, 2, 3))
        moved.translate([5, -3, 1])
        torch.testing.assert_close(coefficients(model, moved), expected, rtol=0, atol=1e-12)
        order = np.random.default_rng(0).permutation(len(atoms))
        torch.testing.assert_close(coefficients(model, atoms[order]), expected[order], rtol=0, atol=1e-12)
        self.assertAlmostEqual(energy(model, atoms[order]), energy(model, atoms), delta=1e-10)

    def test_smoke_training_step_trains_all_three_blocks(self):
        model = build("element_local", 0, "variant.backbone.checkpoint_chunk_size=5")
        unused = one_training_step(self, model)
        local6 = one_training_step(self, build("local6", 0, "variant.backbone.checkpoint_chunk_size=5"))
        self.assertEqual(unused, local6)                 # the same parameter set gets gradients as in Local-6 (2-rank DDP)
        d = model.backbone.sphere_channels
        grad = model.backbone.routing_mlp[0].weight.grad
        for start in (0, d, 2 * d):
            self.assertGreater(grad[:, start:start + d].abs().sum().item(), 0.0)

    def test_inference_checkpoint_rebuilds_the_class(self):
        loaded = roundtrip_inference_checkpoint(self, "element_local")
        self.assertEqual(type(loaded.backbone).__name__, "eSCNMDElementLocalMoeBackbone")


if __name__ == "__main__":
    unittest.main()

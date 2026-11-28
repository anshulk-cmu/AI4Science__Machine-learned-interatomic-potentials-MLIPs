"""Local-3: Local-6 with a 3 A routing radius. Config, router reach, additivity, forces, symmetry, training and checkpoints."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from ase.build import molecule

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from test_local_backbone import DEVICE, SMALL, build, energy, generic, run  # noqa: E402
from test_element_router import batch_of, coefficients  # noqa: E402
from test_training_config import compose  # noqa: E402


def pair(gap):
    """H2O and CH4 with the closest atoms gap angstrom apart (along x)."""
    a, b = generic(molecule("H2O")), generic(molecule("CH4"))
    b.translate([a.positions[:, 0].max() - b.positions[:, 0].min() + gap, 0.0, 0.0])
    for _ in range(50):                            # the closest pair need not lie along x
        b.translate([gap - np.linalg.norm(a.positions[:, None] - b.positions[None], axis=-1).min(), 0.0, 0.0])
    return a, b


def roundtrip_inference_checkpoint(test, variant):
    """Save an MLIPInferenceCheckpoint of a small float64 model, load it with fairchem's predict unit, compare outputs."""
    import hydra
    from omegaconf import OmegaConf
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings, MLIPInferenceCheckpoint
    from fairchem.core.units.mlip_unit.predict import MLIPPredictUnit

    with tempfile.TemporaryDirectory() as tmp:
        cfg = compose(variant, *SMALL).runner.train_eval_unit
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)
        try:
            model = hydra.utils.instantiate(cfg.model).to(DEVICE).eval()
        finally:
            torch.set_default_dtype(previous)
        ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
        path = Path(tmp) / "inference_ckpt.pt"
        torch.save(MLIPInferenceCheckpoint(
            model_config=OmegaConf.to_container(cfg.model, resolve=True),
            model_state_dict=model.state_dict(), ema_state_dict=ema.state_dict(),
            tasks_config=OmegaConf.to_container(cfg.tasks, resolve=True)), path)
        settings = InferenceSettings(base_precision_dtype=torch.float64, use_quaternion_wigner=None,
                                     execution_mode="general", auto_add_default_untrained_tasks=False)
        unit = MLIPPredictUnit(str(path), device=DEVICE, inference_settings=settings)
        loaded = unit.model.module
        atoms = generic(molecule("CH3OH"))
        unit.predict(batch_of(atoms))
        for got, want in zip(run(loaded, atoms), run(model, atoms)):
            torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
        return loaded


def one_training_step(test, model):
    """One AdamW step on an energy and force loss: finite loss, gradients on the router, changed weights."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    e, f = run(model, generic(molecule("CH3OH")))
    loss = e.square().mean() + f.square().mean()
    test.assertTrue(bool(torch.isfinite(loss)))
    loss.backward()
    for name, p in model.backbone.named_parameters():
        if name.startswith(("routing_mlp.", "composition_embedding.")):
            test.assertIsNotNone(p.grad, name)
            test.assertTrue(bool(torch.isfinite(p.grad).all()), name)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer.step()
    test.assertTrue(any(not torch.equal(p, before[n]) for n, p in model.named_parameters() if n.startswith("backbone.routing_mlp")))
    return {n for n, p in model.named_parameters() if p.grad is None}


class Local3Tests(unittest.TestCase):
    def test_config_only_changes_routing_radius(self):
        from omegaconf import OmegaConf

        local = OmegaConf.to_container(compose("local6").runner.train_eval_unit.model, resolve=True)
        short = OmegaConf.to_container(compose("local3").runner.train_eval_unit.model, resolve=True)
        self.assertEqual((short["backbone"]["routing_radius"], short["backbone"]["cutoff"]), (3.0, 6.0))
        short["backbone"]["routing_radius"] = local["backbone"]["routing_radius"]
        self.assertEqual(short, local)

    def test_same_parameters_and_state_dict_as_local6(self):
        short, local = build("local3"), build("local6")
        self.assertEqual(list(short.state_dict()), list(local.state_dict()))
        self.assertEqual(sum(p.numel() for p in short.parameters()), sum(p.numel() for p in local.parameters()))
        self.assertEqual(short.backbone.routing_radius, 3.0)

    def test_composition_matches_a_dense_3_angstrom_reference(self):
        model = build("local3")
        atoms = generic(molecule("CH3OH"))
        data = batch_of(atoms)
        captured = []
        handle = model.backbone.routing_mlp.register_forward_pre_hook(lambda m, args: captured.append(args[0].detach()))
        try:
            model(data)
        finally:
            handle.remove()
        emb = model.backbone.composition_embedding(data.atomic_numbers).detach()
        d = emb.shape[-1]
        weights = (1 - torch.cdist(data.pos, data.pos).square() / 3.0**2).clamp_min(0).pow(3)
        torch.testing.assert_close(captured[0][:, :d], (weights @ emb) / weights.sum(-1, keepdim=True), rtol=0, atol=1e-12)
        self.assertEqual(tuple(captured[0].shape), (len(atoms), 2 * d))

    def test_router_ignores_a_neighbor_between_3_and_6_angstrom(self):
        short, local = build("local3"), build("local6")
        a, b = pair(4.0)
        for model, same in ((short, True), (local, False)):
            alone = coefficients(model, a)
            together = coefficients(model, a + b)[: len(a)]
            self.assertEqual(torch.allclose(together, alone, rtol=0, atol=1e-12), same)
        # the message graph (6 A) still joins the two, so the energy is not additive at 4 A
        delta = energy(short, a + b) - energy(short, a) - energy(short, b)
        self.assertGreater(abs(delta), 1e-8)

    def test_far_fragments_are_additive(self):
        model = build("local3")
        for gap in (6.5, 40.0):
            a, b = pair(gap)
            self.assertAlmostEqual(energy(model, a + b), energy(model, a) + energy(model, b), delta=1e-10)
            torch.testing.assert_close(coefficients(model, a + b), torch.cat((coefficients(model, a), coefficients(model, b))),
                                       rtol=0, atol=1e-12)

    def test_batch_isolation(self):
        model = build("local3")
        a, b = generic(molecule("H2O")), generic(molecule("CH4"))      # both at the origin, separated only by the batch
        torch.testing.assert_close(coefficients(model, a, b), torch.cat((coefficients(model, a), coefficients(model, b))),
                                   rtol=0, atol=1e-12)

    def test_forces_match_finite_differences(self):
        model = build("local3")
        atoms = generic(molecule("CH3OH"))
        forces = run(model, atoms)[1].detach()
        h = 1e-4
        for atom, axis in ((0, 0), (1, 2), (3, 1), (5, 0)):
            plus, minus = atoms.copy(), atoms.copy()
            plus.positions[atom, axis] += h
            minus.positions[atom, axis] -= h
            self.assertAlmostEqual(-(energy(model, plus) - energy(model, minus)) / (2 * h), forces[atom, axis].item(), delta=1e-7)

    def test_rotation_translation_and_permutation(self):
        model = build("local3")
        atoms = generic(molecule("CH3OH"))
        expected = coefficients(model, atoms)
        reference = energy(model, atoms)
        moved = atoms.copy()
        moved.rotate(37.0, (1, 2, 3))
        moved.translate([5, -3, 1])
        torch.testing.assert_close(coefficients(model, moved), expected, rtol=0, atol=1e-12)
        self.assertAlmostEqual(energy(model, moved), reference, delta=1e-6)    # the backbone is equivariant to about 1e-7
        order = np.random.default_rng(0).permutation(len(atoms))
        torch.testing.assert_close(coefficients(model, atoms[order]), expected[order], rtol=0, atol=1e-12)
        self.assertAlmostEqual(energy(model, atoms[order]), reference, delta=1e-10)

    def test_smoke_training_step_and_same_unused_parameters_as_local6(self):
        # DDP needs the same parameters to get gradients on every rank; Local-6 trained on 2 ranks with this set
        self.assertEqual(one_training_step(self, build("local3", 0, "variant.backbone.checkpoint_chunk_size=5")),
                         one_training_step(self, build("local6", 0, "variant.backbone.checkpoint_chunk_size=5")))

    def test_inference_checkpoint_rebuilds_the_radius(self):
        loaded = roundtrip_inference_checkpoint(self, "local3")
        self.assertEqual((type(loaded.backbone).__name__, loaded.backbone.routing_radius), ("eSCNMDLocalMoeBackbone", 3.0))


if __name__ == "__main__":
    unittest.main()

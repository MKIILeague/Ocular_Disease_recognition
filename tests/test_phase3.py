"""Unit checks for v2 model, losses, and checkpoint configuration."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import torch
from captum.attr import LayerGradCam
from torch import nn
from torch.nn import functional as F

from scripts.build_patient_manifest import LABELS
from scripts.train_v2 import TrainConfig, build_optimizer, parse_args, save_checkpoint
from src.dataset import PairedODIRDataset
from src.losses import AsymmetricLossOptimized, MultiTaskLoss, build_multitask_loss, clamped_pos_weight
from src.model_v2 import PairedEyeODIRModel


class LossTests(unittest.TestCase):
    def test_asl_matches_clipped_focal_formula_and_has_finite_extreme_gradients(self) -> None:
        logits = torch.tensor([-100.0, -1.0, 0.0, 1.0, 100.0], requires_grad=True)
        labels = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0])
        positive = logits.detach().sigmoid()
        negative = (1 - positive + 0.05).clamp_max(1)
        probability = torch.where(labels.bool(), positive, negative)
        gamma = torch.where(labels.bool(), 1.0, 4.0)
        expected_logs = torch.where(labels.bool(), F.logsigmoid(logits.detach()), negative.log())
        expected = (-expected_logs * (1 - probability).pow(gamma)).mean()
        result = AsymmetricLossOptimized()(logits, labels)
        torch.testing.assert_close(result, expected)
        result.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(
            AsymmetricLossOptimized(0, 0, 0)(logits, labels),
            F.binary_cross_entropy_with_logits(logits, labels),
        )

    def test_wbce_clamps_weights_and_excludes_invalid_training_eyes(self) -> None:
        labels = torch.zeros(12, 3)
        labels[0, 0] = 1
        labels[:, 2] = 1
        torch.testing.assert_close(clamped_pos_weight(labels), torch.tensor([8.0, 1.0, 1.0]))
        eyes = torch.stack((labels, torch.ones_like(labels)), dim=1)
        masks = torch.tensor([[True, False]]).repeat(len(labels), 1)
        criterion = build_multitask_loss("wbce", labels, eyes, masks)
        torch.testing.assert_close(criterion.eye_loss.pos_weight, torch.tensor([8.0, 1.0, 1.0]))

    def test_masked_auxiliary_loss_and_accumulation_match_the_full_batch(self) -> None:
        patients = torch.tensor([[0.0], [1.0], [0.0]])
        eyes = torch.tensor([[[1.0], [0.0]], [[0.0], [1.0]], [[1.0], [0.0]]])
        masks = torch.tensor([[True, False], [False, False], [True, True]])
        patient_logits = torch.zeros_like(patients, requires_grad=True)
        eye_logits = torch.zeros_like(eyes).masked_fill(~masks.unsqueeze(-1), float("nan")).requires_grad_()
        pointwise = nn.BCEWithLogitsLoss(reduction="none")
        criterion = MultiTaskLoss(pointwise, pointwise, lambda_aux=0.3)
        full = criterion(patient_logits, eye_logits, patients, eyes, masks)
        torch.testing.assert_close(full, torch.tensor(1.3 * math.log(2)))
        data = (patient_logits, eye_logits, patients, eyes, masks)
        accumulated = sum(criterion(*(value[part] for value in data), counts=(3, 2, 1))
                          for part in (slice(0, 2), slice(2, 3)))
        torch.testing.assert_close(accumulated, full)
        for a, b in zip(torch.autograd.grad(full, data[:2]), torch.autograd.grad(accumulated, data[:2])):
            torch.testing.assert_close(a, b)
        no_aux = criterion(patient_logits, eye_logits, patients, eyes, torch.zeros_like(masks))
        torch.testing.assert_close(no_aux, torch.tensor(math.log(2)))


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(min(cls.previous_threads, 2))

    @classmethod
    def tearDownClass(cls) -> None:
        torch.set_num_threads(cls.previous_threads)

    def test_shared_encoder_outputs_and_captum_layer(self) -> None:
        model = PairedEyeODIRModel(weights=None).eval()
        left, right = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            output = model(left, right)
            swapped = model(right, left)
        self.assertEqual(output.patient.shape, (1, 8))
        self.assertEqual(output.eyes.shape, (1, 2, 8))
        torch.testing.assert_close(output.eyes.flip(1), swapped.eyes)
        cam = LayerGradCam(model.patient_logits, model.target_layer).attribute((left, right), target=0)
        self.assertEqual(cam.shape, (2, 1, 2, 2))
        self.assertTrue(torch.isfinite(cam).all())

    def test_demographics_branch_and_optimizer_groups(self) -> None:
        model = PairedEyeODIRModel(use_demographics=True, weights=None).eval()
        eyes = torch.zeros(1, 3, 32, 32)
        with torch.no_grad():
            with self.assertRaises(ValueError):
                model(eyes, eyes)
            first = model(eyes, eyes, torch.tensor([[-1.0, 0.0]]))
            second = model(eyes, eyes, torch.tensor([[1.0, 1.0]]))
        torch.testing.assert_close(first.eyes, second.eyes)
        self.assertFalse(torch.equal(first.patient, second.patient))
        optimizer = build_optimizer(model)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-4, 5e-4])
        grouped_parameters = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertEqual(grouped_parameters, {id(p) for p in model.parameters()})


class TrainingConfigurationTests(unittest.TestCase):
    def test_cli_defaults_and_wbce_demographics_switch(self) -> None:
        self.assertEqual(parse_args([]), TrainConfig())
        config = parse_args(["--loss", "wbce", "--use-demographics", "--smoke-test"])
        self.assertEqual(config.loss, "wbce")
        self.assertTrue(config.use_demographics and config.smoke_test)

    def test_checkpoint_records_model_configuration_and_frozen_metadata(self) -> None:
        model = Mock(spec=PairedEyeODIRModel)
        model.gradient_checkpointing = True
        model.state_dict.return_value = {"a.weight": torch.ones(3)}
        train = Mock(spec=PairedODIRDataset)
        train.clahe, train.age_mean, train.age_std = None, 55.0, 14.0
        with TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, model, TrainConfig(), train, 3, {"macro_ap": 0.42}, (10, 20), {"a": "hash"})
            checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        self.assertEqual(checkpoint["label_order"], LABELS)
        self.assertEqual(checkpoint["best_epoch"], 3)
        self.assertEqual(checkpoint["best_validation_macro_ap"], 0.42)
        self.assertEqual(checkpoint["preprocessing"]["resolution"], 320)
        self.assertEqual(checkpoint["frozen_input_sha256"], {"a": "hash"})
        torch.testing.assert_close(checkpoint["model_state"]["a.weight"], torch.ones(3))


if __name__ == "__main__":
    unittest.main()

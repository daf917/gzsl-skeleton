import unittest

import numpy as np
import torch
from torch.utils.data import TensorDataset

from data.few_shot import (
    EpisodicDataLoader,
    FewShotModel,
    FewShotSampler,
    TestTimeAdaptation as Adaptation,
    evaluate_few_shot,
    run_few_shot_experiment,
    train_few_shot,
)
from scripts.test_few_shot import evaluate


class Encoder(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.feature_dim = dim
        self.scale = torch.nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return {"global_composed": x * self.scale}


class FewShotTests(unittest.TestCase):
    def test_noise_is_near_chance(self):
        features = torch.randn(500, 128, generator=torch.Generator().manual_seed(17))
        labels = torch.arange(5).repeat_interleave(100)
        data = TensorDataset(features, labels)
        for k in (2, 4, 8, 16):
            result = run_few_shot_experiment(Encoder(128), data, k, 5, 100, "cpu", seed=42)
            self.assertAlmostEqual(result["accuracy"], 20, delta=8)

    def test_sampler_is_disjoint_and_covers_all_classes(self):
        sampler = FewShotSampler(np.repeat([1, 3, 5, 7], 3), 2, 3, 2, shuffle=False)
        self.assertEqual(sorted(sampler), list(range(12)))
        self.assertEqual(list(sampler), list(sampler))
        with self.assertRaises(ValueError):
            FewShotSampler([0, 0, 1], 2, 2)

    def test_incomplete_or_duplicate_episodes_fail(self):
        data = TensorDataset(torch.eye(6), torch.tensor([1, 1, 1, 2, 2, 2]))
        with self.assertRaises(ValueError):
            EpisodicDataLoader(data, num_way=2, num_shots=3)
        data.sample_ids = [0, 1, 2, 2, 3, 4]
        with self.assertRaises(ValueError):
            EpisodicDataLoader(data, num_way=2, num_shots=2)
        with self.assertRaises(ValueError):
            evaluate_few_shot(Encoder(2), [(torch.eye(2), torch.tensor([1, 2]))], "cpu", 2)

    def test_held_out_labels_and_noncontiguous_class_ids(self):
        labels = torch.tensor([1, 2, 7, 7, 1, 2])
        samples = torch.eye(3)[[0, 1, 2, 2, 0, 1]]
        model = Encoder(3)
        self.assertEqual(evaluate_few_shot(model, [(samples, labels)], "cpu", 3), 100)
        samples[3:] = samples[:3]
        self.assertEqual(evaluate_few_shot(model, [(samples, labels)], "cpu", 3), 0)

    def test_batched_training_and_validation_use_separate_queries(self):
        calls = []
        model = Encoder(12)
        model.register_forward_pre_hook(lambda _, args: calls.append(args[0].argmax(1).tolist()))
        labels = torch.tensor([1, 2, 7]).repeat_interleave(4)
        train = TensorDataset(torch.eye(12), labels)
        validation = TensorDataset(torch.eye(12) * 2, labels)
        train.sample_ids = np.arange(12)
        validation.sample_ids = np.arange(12, 24)
        loader = EpisodicDataLoader(train, 3, 2, 3, batch_size=2, seed=17)
        val_loader = EpisodicDataLoader(validation, 3, 2, 3, batch_size=2, seed=18)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        train_few_shot(model, loader, val_loader, optimizer, "cpu", num_epochs=1, num_way=3)
        self.assertEqual(len(calls), 12)
        for support, query in zip(calls[::2], calls[1::2]):
            self.assertEqual((len(support), len(query), len(set(support + query))), (6, 3, 9))
        validation.sample_ids[0] = train.sample_ids[0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            train_few_shot(model, loader, val_loader, optimizer, "cpu", num_epochs=1, num_way=3)

    def test_adaptation_preserves_base_model_and_class_ids(self):
        model = FewShotModel(Encoder(2), num_way=2)
        adapter = Adaptation(model, num_steps=1)
        ids = torch.tensor([3, 11])
        prediction = adapter.adapt(torch.eye(2), ids, torch.eye(2).flip(0), torch.eye(2))
        self.assertEqual(prediction.tolist(), [11, 3])
        torch.testing.assert_close(model.base_model.scale, torch.ones(2))

    def test_fixed_split_rejects_overlapping_ids(self):
        data = TensorDataset(torch.eye(2), torch.tensor([1, 2]))
        data.sample_ids = np.arange(2)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            evaluate(Encoder(2), data, data, 1, 42, "cpu", 2)

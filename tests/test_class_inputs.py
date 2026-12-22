import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data import GZSLSplit
from data.text_prompts import PKU_MMD_CLASSES, load_class_prompts
from scripts import build_reproducibility_assets as assets


class ClassInputTests(unittest.TestCase):
    def test_all_manifests_match_released_inputs(self):
        released = assets.ROOT / "data" / "splits"
        with TemporaryDirectory() as tmp, patch.object(assets, "ROOT", Path(tmp)):
            assets.write_splits()
            generated = Path(tmp) / "data" / "splits"
            paths = sorted(generated.glob("*/*.json"))
            self.assertEqual(len(paths), 21)
            for path in paths:
                original = released / path.relative_to(generated)
                for suffix in (".csv", ".json"):
                    self.assertEqual(path.with_suffix(suffix).read_text(encoding="utf-8"),
                                     original.with_suffix(suffix).read_text(encoding="utf-8"))
                obj = json.loads(path.read_text(encoding="utf-8"))
                split = GZSLSplit(obj["dataset"], path.name.split("_")[0], obj["split_index"])
                names, parts = load_class_prompts(obj["dataset"], split.get_all_classes())
                with path.with_suffix(".csv").open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), len(names))
                for row in rows:
                    index = int(row["class_id"])
                    self.assertEqual(row["name"], names[index])
                    self.assertEqual(int(row["one_based_label"]), index + 1)
                    self.assertEqual(len(parts[index]), 6)

    def test_pku_action_order(self):
        self.assertEqual(len(set(PKU_MMD_CLASSES)), 51)
        self.assertEqual(PKU_MMD_CLASSES[22:25], (
            "playing with phone/tablet", "point finger at the other person",
            "pointing to something with finger",
        ))
        self.assertIn(24, GZSLSplit("pku_mmd", "provided", 1).get_unseen_classes())
        _, parts = load_class_prompts("pku_mmd", [28, 37])
        self.assertNotEqual(parts[28], parts[37])

    def test_stale_pku_names_are_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "pku_mmd"
            folder.mkdir()
            original = GZSLSplit("pku_mmd", "provided", 1).path
            manifest = json.loads(original.read_text(encoding="utf-8"))
            for row in manifest["unseen_classes"]:
                if row["class_id"] == 24:
                    row["name"] = "run"
            (folder / original.name).write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class 24"):
                GZSLSplit("pku_mmd", "provided", 1, tmp)

            path = assets.ROOT / "data" / "prompts" / "pku_mmd.json"
            prompts = json.loads(path.read_text(encoding="utf-8"))
            prompts[22]["action_class"] = "ride bike"
            (Path(tmp) / path.name).write_text(json.dumps(prompts), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "class 22"):
                load_class_prompts("pku_mmd", [22], tmp)

    def test_same_part_descriptions_have_distinct_global_tokens(self):
        import clip
        import torch
        from models.gzsl_model import GZSLModel
        from models.text_encoder import TextEncoder
        from types import SimpleNamespace

        names, parts = load_class_prompts("ntu60", [9, 33])
        self.assertEqual(parts[9], parts[33])
        backbone = torch.nn.Module()
        backbone.text_projection = torch.eye(16)
        backbone.context_length = 77
        backbone.encode_text = lambda tokens: tokens[:, :16].float()
        with patch.object(clip, "load", return_value=(backbone, None)):
            model = SimpleNamespace(text_encoder=TextEncoder(feature_dim=16))
            anchors, _ = GZSLModel.encode_text(model, [9, 33], names, parts)
        self.assertFalse(anchors[0].equal(anchors[1]))

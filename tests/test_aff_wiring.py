import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, relative_path: str):
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class AffWiringTests(unittest.TestCase):
    def test_parser_accepts_aff_head(self):
        from src.cli.args import build_parser

        parser = build_parser()
        head_action = next(action for action in parser._actions if action.dest == "head")

        self.assertIn("aff", head_action.choices)

    def test_train_build_backbone_uses_dinov3_backend(self):
        import train

        calls = {}

        class DummyBackbone:
            def __init__(self, **kwargs):
                calls.update(kwargs)

            def to(self, device):
                calls["device"] = device
                return self

        args = SimpleNamespace(
            repo_dir="/repo",
            ckpt="/ckpt",
            img_size=224,
            patch_size=16,
            tune="none",
        )

        with mock.patch.object(train, "BackboneWrapper", DummyBackbone):
            train.build_backbone_from_args(args, device="cpu", verbose=False)

        self.assertEqual(calls["backend"], "dinov3")
        self.assertEqual(calls["repo_dir"], "/repo")
        self.assertEqual(calls["ckpt"], "/ckpt")

    def test_train_build_head_uses_aff_parameters(self):
        import train

        captured = {}

        class DummyAFFHead:
            def __init__(self, cfg):
                captured["cfg"] = cfg

            def to(self, device):
                captured["device"] = device
                return self

        args = SimpleNamespace(
            head="aff",
            aff_keep_ratio=0.75,
            aff_lambda_align=1.25,
            aff_lambda_fuse=0.8,
            aff_order="fuse,filter,align",
            aff_use_align=True,
            aff_use_filter=True,
            aff_use_fuse=False,
            aff_reducer="topk_mean",
            aff_topk=9,
            aff_token_dropout=0.3,
        )

        with mock.patch.object(train, "AFFHead", DummyAFFHead):
            train.build_head_from_args(args, L=196, device="cpu")

        cfg = captured["cfg"]
        self.assertEqual(cfg.keep_ratio, 0.75)
        self.assertEqual(cfg.lambda_align, 1.25)
        self.assertEqual(cfg.lambda_fuse, 0.8)
        self.assertEqual(cfg.order, "fuse,filter,align")
        self.assertFalse(cfg.use_fuse)
        self.assertEqual(cfg.reducer, "topk_mean")
        self.assertEqual(cfg.topk, 9)
        self.assertEqual(cfg.token_dropout_p, 0.3)

    def test_json_logger_exposes_append_helpers(self):
        from src.utils import json_logger

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "run.jsonl"
            record = json_logger.base_record({"seed": 42})
            json_logger.append_jsonl(path, record)

            self.assertTrue(path.exists())
            payload = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(payload["args"]["seed"], 42)


if __name__ == "__main__":
    unittest.main()

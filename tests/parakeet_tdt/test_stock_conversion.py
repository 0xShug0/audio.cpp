"""Checkpoint allowlist of the stock and Ultra converter; no checkpoint needed.

Run: python -m unittest discover -s tests/parakeet_tdt -p test_stock_conversion.py
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

MODULE = Path(__file__).resolve().parents[2] / "tools/gguf/parakeet_tdt_convert.py"
spec = importlib.util.spec_from_file_location("convert_parakeet_tdt", MODULE)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)

STOCK = "3a2026366188c8c68598edbbff92f8d11590a08e0ae2e6775544e7b07d6a5e11"
ULTRA = "c9608f36d0ab956c14bfcc525479b0746b3b42a56f6949ec85c14eb7466717dc"


class StockConversionTests(unittest.TestCase):
    def convert(self, digest):
        """Run the converter on a fake checkpoint; return the config mode it embeds."""
        modes = []

        def native(command, check):
            config = command[command.index("--sidecar") + 1].removesuffix("=config.json")
            modes.append(json.loads(Path(config).read_text())["encoder_config"]["subsampling_scale_mode"])

        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            (source / "model.safetensors").write_bytes(b"fake")
            (source / "config.json").write_text(json.dumps(
                {"model_type": "parakeet_tdt", "encoder_config": {"scale_input": False}}))
            argv = ["convert", "--source", root, "--converter", "audiocpp_gguf", "--output", f"{root}/out.gguf"]
            with mock.patch("sys.argv", argv), mock.patch.object(converter.subprocess, "run", native), \
                    mock.patch.object(converter.hashlib, "sha256") as sha256:
                sha256.return_value.hexdigest.return_value = digest
                try:
                    converter.main()
                except ValueError as error:
                    self.assertEqual(modes, [])
                    return str(error)
        return modes

    def test_pinned_checkpoints_are_marked_and_converted(self):
        self.assertEqual(self.convert(STOCK), ["config"])
        self.assertEqual(self.convert(ULTRA), ["config"])

    def test_any_other_checkpoint_is_rejected(self):
        self.assertIn("do not mark prepared variants", self.convert("0" * 64))


if __name__ == "__main__":
    unittest.main()

"""Fluid Speech conversion edge cases; no checkpoint needed (requires torch).

Run: python -m unittest discover -s tests/parakeet_tdt -p test_fluid_speech_conversion.py
"""
import importlib.util
import unittest
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2] / "tools/gguf/fluid_speech_convert.py"
spec = importlib.util.spec_from_file_location("convert_fluid_speech", MODULE)
converter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(converter)


class FluidSpeechConversionTests(unittest.TestCase):
    def test_names_map_to_the_parakeet_layout(self):
        cases = {
            "encoder.fv_insert.mix.weight": "encoder.frame_cleaner.mix.weight",
            "encoder.pre_encode.conv.2.bias": "encoder.subsampling.layers.2.bias",
            "encoder.pre_encode.out.weight": "encoder.subsampling.linear.weight",
            "encoder.layers.3.self_attn.linear_pos.weight": "encoder.layers.3.self_attn.relative_k_proj.weight",
            "encoder.layers.3.self_attn.pos_bias_u": "encoder.layers.3.self_attn.bias_u",
            "encoder.layers.3.conv.batch_norm.running_var": "encoder.layers.3.conv.norm.running_var",
            "decoder.prediction.dec_rnn.lstm.weight_ih_l1": "decoder.lstm.weight_ih_l1",
            "joint.pred.bias": "decoder.decoder_projector.bias",
            "joint.enc.weight": "encoder_projector.weight",
            "joint.joint_net.2.weight": "joint.head.weight",
        }
        for source, target in cases.items():
            self.assertEqual(converter.target_name(source), target)
        self.assertIsNone(converter.target_name("preprocessor.featurizer.window"))
        self.assertIsNone(converter.target_name("encoder.layers.0.conv.batch_norm.num_batches_tracked"))
        with self.assertRaises(ValueError):
            converter.target_name("clean_mode.layers.0.self_attn.linear_q.A")

    def test_subsampling_projection_cancels_the_loader_scale(self):
        import torch

        weight, bias = torch.randn(4, 3), torch.randn(4)
        tensors = {"encoder.subsampling.linear.weight": weight.clone(),
                   "encoder.subsampling.linear.bias": bias.clone(),
                   "encoder.layers.0.norm_out.weight": torch.ones(4)}
        converter.cancel_loader_input_scale(tensors, 1024)
        # The loader multiplies by sqrt(1024) = 32; a power of two round-trips exactly.
        self.assertTrue(torch.equal(tensors["encoder.subsampling.linear.weight"] * 32, weight))
        self.assertTrue(torch.equal(tensors["encoder.subsampling.linear.bias"] * 32, bias))
        self.assertTrue(torch.equal(tensors["encoder.layers.0.norm_out.weight"], torch.ones(4)))

    def test_clean_mode_folds_like_the_publisher_loader(self):
        import torch

        torch.manual_seed(0)
        lstm = "decoder.prediction.dec_rnn.lstm"
        state = {
            f"{lstm}.weight_ih_l0": torch.randn(8, 2),
            f"{lstm}.bias_ih_l0": torch.randn(8),
            "joint.pred.bias": torch.randn(2),
            "encoder.layers.0.self_attn.linear_q.weight": torch.randn(3, 3),
            "encoder.layers.0.conv.pointwise_conv1.weight": torch.randn(6, 3, 1),
        }
        adapter = {
            "decoder_input": torch.randn(2),
            "joint_hidden": torch.randn(2),
            "layers.0.self_attn.linear_q.A": torch.randn(1, 3),
            "layers.0.self_attn.linear_q.B": torch.randn(3, 1),
            "layers.0.conv.pointwise_conv1.A": torch.randn(1, 3),
            "layers.0.conv.pointwise_conv1.B": torch.randn(6, 1),
        }
        original = {key: value.clone() for key, value in state.items()}
        expected_q = original["encoder.layers.0.self_attn.linear_q.weight"] + 2.0 * (
            adapter["layers.0.self_attn.linear_q.B"] @ adapter["layers.0.self_attn.linear_q.A"])
        expected_pw = original["encoder.layers.0.conv.pointwise_conv1.weight"] + 2.0 * (
            adapter["layers.0.conv.pointwise_conv1.B"] @ adapter["layers.0.conv.pointwise_conv1.A"]).view(6, 3, 1)
        expected_bias = original[f"{lstm}.bias_ih_l0"] + original[f"{lstm}.weight_ih_l0"] @ adapter["decoder_input"]
        expected_joint = original["joint.pred.bias"] + adapter["joint_hidden"]

        converter.fold_clean_mode(state, dict(adapter), 2.0)
        torch.testing.assert_close(state["encoder.layers.0.self_attn.linear_q.weight"], expected_q)
        torch.testing.assert_close(state["encoder.layers.0.conv.pointwise_conv1.weight"], expected_pw)
        torch.testing.assert_close(state[f"{lstm}.bias_ih_l0"], expected_bias)
        torch.testing.assert_close(state["joint.pred.bias"], expected_joint)

    def test_clean_mode_rejects_an_adapter_for_a_missing_weight(self):
        import torch

        lstm = "decoder.prediction.dec_rnn.lstm"
        state = {f"{lstm}.weight_ih_l0": torch.zeros(4, 2), f"{lstm}.bias_ih_l0": torch.zeros(4),
                 "joint.pred.bias": torch.zeros(2)}
        adapter = {"decoder_input": torch.zeros(2), "joint_hidden": torch.zeros(2),
                   "layers.9.feed_forward1.linear1.A": torch.zeros(1, 2),
                   "layers.9.feed_forward1.linear1.B": torch.zeros(2, 1)}
        with self.assertRaises(KeyError):
            converter.fold_clean_mode(state, adapter, 1.0)


if __name__ == "__main__":
    unittest.main()

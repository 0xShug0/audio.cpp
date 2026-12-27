"""Unit coverage for the Piper ONNX -> safetensors converter helpers.

The three export styles seen in rhasspy/piper-voices are covered: the duration
affine scale constant-folded into an initializer, computed by a runtime Exp
node, and folded under an anonymous initializer name with stripped node names.
"""

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/gguf"))

try:
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    import piper_tts_onnx_weights_prepare as conv
except ImportError:
    print("piper_tts conversion test skipped: onnx/safetensors are not available")
    sys.exit(77)


def graph_with(nodes, initializers, inputs=()):
    return helper.make_graph(
        list(nodes),
        "piper-test",
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [None]) for name in inputs],
        [],
        list(initializers),
    )


def initializer(name, values):
    return numpy_helper.from_array(np.asarray(values, np.float32), name=name)


class AffineScaleTest(unittest.TestCase):
    def arrays(self, graph):
        out = {}
        for item in graph.initializer:
            value = numpy_helper.to_array(item)
            if np.issubdtype(value.dtype, np.floating):
                out[item.name] = value.astype(np.float32, copy=False)
        return out

    def check(self, graph):
        scale = conv.affine_scale(graph, self.arrays(graph))
        np.testing.assert_allclose(scale, [[2.0], [3.0]], rtol=1e-6)

    def test_folded_initializer(self):
        graph = graph_with(
            [
                helper.make_node("Sub", ["x", "dp.flows.0.m"], ["s"], name="/dp/flows.0/Sub"),
                helper.make_node("Mul", ["s", "/dp/flows.0/Exp_output_0"], ["y"], name="/dp/flows.0/Mul"),
            ],
            [initializer("dp.flows.0.m", [[0.1], [0.2]]), initializer("/dp/flows.0/Exp_output_0", [[2.0], [3.0]])],
        )
        self.check(graph)

    def test_runtime_exp_node(self):
        graph = graph_with(
            [
                helper.make_node("Sub", ["x", "dp.flows.0.m"], ["s"], name="/dp/flows.0/Sub"),
                helper.make_node("Exp", ["onnx::Exp_1"], ["e"], name="/dp/flows.0/Exp"),
                helper.make_node("Mul", ["s", "e"], ["y"], name="/dp/flows.0/Mul"),
            ],
            [initializer("dp.flows.0.m", [[0.1], [0.2]]), initializer("onnx::Exp_1", [[np.log(2.0)], [np.log(3.0)]])],
        )
        self.check(graph)

    def test_stripped_node_names(self):
        graph = graph_with(
            [
                helper.make_node("Sub", ["x", "dp.flows.0.m"], ["onnx::Mul_1"], name="Sub_1"),
                helper.make_node("Mul", ["onnx::Mul_1", "onnx::Mul_2"], ["y"], name="Mul_2"),
            ],
            [initializer("dp.flows.0.m", [[0.1], [0.2]]), initializer("onnx::Mul_2", [[2.0], [3.0]])],
        )
        self.check(graph)

    def test_missing_scale_raises(self):
        graph = graph_with(
            [helper.make_node("Sub", ["x", "dp.flows.0.m"], ["s"])],
            [initializer("dp.flows.0.m", [[0.1], [0.2]])],
        )
        with self.assertRaises(RuntimeError):
            conv.affine_scale(graph, self.arrays(graph))


class ConvNamingTest(unittest.TestCase):
    def test_bias_sibling_names_the_weight(self):
        graph = graph_with(
            [
                helper.make_node(
                    "Conv",
                    ["act", "onnx::Conv_7", "flow.flows.6.enc.in_layers.0.bias"],
                    ["out"],
                    name="Conv_42",
                )
            ],
            [],
        )
        self.assertEqual(conv.conv_weight_names(graph), {"onnx::Conv_7": "flow.flows.6.enc.in_layers.0.weight"})

    def test_node_path_fallback(self):
        graph = graph_with(
            [helper.make_node("Conv", ["act", "onnx::Conv_8"], ["out"], name="/flow/flows.6/enc/in_layers.1/Conv")],
            [],
        )
        self.assertEqual(conv.conv_weight_names(graph), {"onnx::Conv_8": "flow.flows.6.enc.in_layers.1.weight"})

    def test_unnameable_conv_raises(self):
        graph = graph_with([helper.make_node("Conv", ["act", "onnx::Conv_9"], ["out"], name="Conv_99")], [])
        with self.assertRaises(RuntimeError):
            conv.conv_weight_names(graph)

    def test_semantic_name_skip_rules(self):
        self.assertEqual(conv.semantic_name("sid", {}), "enc_p.emb.weight")
        self.assertEqual(conv.semantic_name("dec.conv_pre.weight", {}), "dec.conv_pre.weight")
        self.assertIsNone(conv.semantic_name("onnx::Exp_1", {}))
        self.assertIsNone(conv.semantic_name("/dp/Split_output_0", {}))


def voice_config(**overrides):
    config = {
        "num_speakers": 1,
        "speaker_id_map": {},
        "num_symbols": 256,
        "audio": {"sample_rate": 22050},
        "espeak": {"voice": "en-us"},
        "language": {"family": "en", "code": "en_US"},
        "phoneme_id_map": {"a": [14]},
    }
    config.update(overrides)
    return config


class ValidateConfigTest(unittest.TestCase):
    def test_single_speaker_english_passes(self):
        conv.validate_voice_config(voice_config(), graph_with([], []))

    def test_multi_speaker_rejected(self):
        with self.assertRaises(RuntimeError):
            conv.validate_voice_config(voice_config(num_speakers=904), graph_with([], []))

    def test_sid_graph_input_rejected(self):
        with self.assertRaises(RuntimeError):
            conv.validate_voice_config(voice_config(), graph_with([], [], inputs=["input", "sid"]))

    def test_non_english_rejected(self):
        config = voice_config(espeak={"voice": "de"}, language={"family": "de", "code": "de_DE"})
        with self.assertRaises(RuntimeError):
            conv.validate_voice_config(config, graph_with([], []))

    def test_speaker_id_map_alone_does_not_reject_single_speaker(self):
        conv.validate_voice_config(voice_config(speaker_id_map={"voice": 0}), graph_with([], []))

    def test_non_espeak_phoneme_type_rejected(self):
        with self.assertRaises(RuntimeError):
            conv.validate_voice_config(voice_config(phoneme_type="text"), graph_with([], []))

    def test_missing_phoneme_type_accepted(self):
        # Older Piper configs omit phoneme_type but are still eSpeak voices.
        conv.validate_voice_config(voice_config(), graph_with([], []))


def tiny_shapes(kind):
    hidden, inter, filt = 8, 8, 16
    shapes = {
        "enc_p.emb.weight": (10, hidden),
        "enc_p.proj.weight": (2 * inter, hidden, 1),
        "enc_p.encoder.attn_layers.0.emb_rel_k": (1, 9, hidden // 2),
        "enc_p.encoder.attn_layers.1.emb_rel_k": (1, 9, hidden // 2),
        "enc_p.encoder.ffn_layers.0.conv_1.weight": (filt, hidden, 3),
        "enc_p.encoder.ffn_layers.0.conv_2.weight": (hidden, filt, 3),
        "enc_p.encoder.ffn_layers.1.conv_1.weight": (filt, hidden, 3),
        "enc_p.encoder.ffn_layers.1.conv_2.weight": (hidden, filt, 3),
        "dec.conv_pre.weight": (16, inter, 7),
        "dec.ups.0.weight": (16, 8, 4),
        "dec.ups.1.weight": (8, 4, 4),
        "dec.conv_post.weight": (1, 4, 7),
        "dp.flows.0.m": (2, 1),
        "dp.flows.1.proj.weight": (29, hidden, 1),
        "dp.flows.3.proj.weight": (29, hidden, 1),
        "dp.convs.convs_sep.0.weight": (hidden, 1, 3),
        "dp.flows.1.convs.convs_sep.0.weight": (hidden, 1, 3),
        "dp.flows.3.convs.convs_sep.0.weight": (hidden, 1, 3),
        "dp.flows.3.convs.convs_sep.1.weight": (hidden, 1, 3),
        "dp.flows.3.convs.convs_sep.2.weight": (hidden, 1, 3),
        "flow.flows.0.pre.weight": (hidden, inter // 2, 1),
        "flow.flows.2.pre.weight": (hidden, inter // 2, 1),
        "flow.flows.0.enc.in_layers.0.weight": (2 * hidden, hidden, 5),
        "flow.flows.2.enc.in_layers.0.weight": (2 * hidden, hidden, 5),
        "flow.flows.0.enc.in_layers.1.weight": (2 * hidden, hidden, 5),
    }
    kernels = [3, 5]
    rows = [[1, 2], [1, 3]] if kind == "single" else [[1, 3], [1, 3]]
    nodes = [
        helper.make_node("ConvTranspose", ["x", "dec.ups.0.weight"], ["y"], strides=[2]),
        helper.make_node("ConvTranspose", ["x", "dec.ups.1.weight"], ["y"], strides=[2]),
        helper.make_node("Conv", ["x", "dp.flows.3.convs.convs_sep.0.weight"], ["y"], dilations=[1]),
        helper.make_node("Conv", ["x", "dp.flows.3.convs.convs_sep.1.weight"], ["y"], dilations=[3]),
        helper.make_node("Conv", ["x", "dp.flows.3.convs.convs_sep.2.weight"], ["y"], dilations=[9]),
    ]
    stage_channels = [8, 4]
    convs = (lambda b, j: f"dec.resblocks.{b}.convs.{j}.weight") if kind == "single" else (
        lambda b, j: f"dec.resblocks.{b}.convs1.{j}.weight"
    )
    for block in range(4):
        channels = stage_channels[block // 2]
        for layer in range(2):
            shapes[convs(block, layer)] = (channels, channels, kernels[block % 2])
            if block < 2:
                rows_block = rows[block]
                nodes.append(
                    helper.make_node("Conv", ["x", convs(block, layer)], ["y"], dilations=[rows_block[layer]])
                )
    return shapes, graph_with(nodes, []), kernels, rows


class InferArchitectureTest(unittest.TestCase):
    def check(self, kind):
        shapes, graph, kernels, rows = tiny_shapes(kind)
        arch = conv.infer_architecture(graph, shapes)
        self.assertEqual(arch["vocab_size"], 10)
        self.assertEqual((arch["hidden_channels"], arch["inter_channels"], arch["filter_channels"]), (8, 8, 16))
        self.assertEqual((arch["attention_heads"], arch["encoder_layers"]), (2, 2))
        self.assertEqual(arch["upsample_initial_channels"], 16)
        self.assertEqual(arch["upsample_rates"], [2, 2])
        self.assertEqual(arch["upsample_kernel_sizes"], [4, 4])
        self.assertEqual(arch["resblock_kind"], kind)
        self.assertEqual(arch["resblock_kernel_sizes"], kernels)
        self.assertEqual(arch["resblock_dilation_sizes"], rows)
        self.assertEqual((arch["flow_count"], arch["flow_layers"]), (2, 2))
        self.assertEqual(
            arch["stochastic_duration"],
            {"inverse_flows": [3, 1], "dilations": [1, 3, 9], "spline_bins": 10},
        )

    def test_single_conv_resblocks(self):
        self.check("single")

    def test_paired_conv_resblocks(self):
        self.check("paired")

    def test_nonstandard_kernels_rejected(self):
        for name, shape in [
            ("enc_p.encoder.ffn_layers.0.conv_1.weight", (16, 8, 5)),
            ("flow.flows.0.enc.in_layers.0.weight", (16, 8, 3)),
            ("dec.conv_pre.weight", (16, 8, 5)),
            ("dec.conv_post.weight", (1, 4, 5)),
        ]:
            shapes, graph, _, _ = tiny_shapes("single")
            shapes[name] = shape
            with self.assertRaises(RuntimeError, msg=name):
                conv.infer_architecture(graph, shapes)


class FilterTensorsTest(unittest.TestCase):
    def tiny_tensors(self):
        shapes, graph, _, _ = tiny_shapes("single")
        arch = conv.infer_architecture(graph, shapes)
        tensors = {name: np.zeros(shape, np.float32) for name, shape in conv.expected_shapes(arch).items()}
        for layer in range(arch["encoder_layers"]):
            for table in ("emb_rel_k", "emb_rel_v"):
                tensors[f"enc_p.encoder.attn_layers.{layer}.{table}"] = np.zeros((1, 9, 4), np.float32)
        tensors["dp.flows.0.affine_scale"] = np.ones((2, 1), np.float32)
        return arch, tensors

    def test_unexpected_tensors_dropped(self):
        arch, tensors = self.tiny_tensors()
        tensors["dp.training_only"] = np.zeros((3,), np.float32)
        filtered = conv.validate_and_filter_tensors(tensors, arch)
        self.assertNotIn("dp.training_only", filtered)
        self.assertIn("dp.flows.0.affine_scale", filtered)
        self.assertEqual(len(filtered), len(tensors) - 1)

    def test_missing_tensor_rejected(self):
        arch, tensors = self.tiny_tensors()
        del tensors["enc_p.proj.weight"]
        with self.assertRaises(RuntimeError):
            conv.validate_and_filter_tensors(tensors, arch)


if __name__ == "__main__":
    unittest.main()

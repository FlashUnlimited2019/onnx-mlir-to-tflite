#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Verify optional LayerNormalization bias across ranks and layout modes."""

import argparse
import itertools
import os
from pathlib import Path
import subprocess

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.utils import Extractor
import onnxruntime as ort
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema


def fixtures():
    nodes, initializers, outputs, info, cases = [], [], [], [], []
    inputs = [
        helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 4, 8]),
        helper.make_tensor_value_info("scale", TensorProto.FLOAT, [8]),
        helper.make_tensor_value_info("bias", TensorProto.FLOAT, [8]),
    ]
    shapes = [[12, 8], [2, 6, 8], [1, 3, 4, 8], [1, 2, 2, 3, 8], [2, 6, 8, 1]]
    for shape, bias_kind, runtime_scale, negative_axis in itertools.product(
        shapes,
        ("omitted", "empty", "zero", "constant", "runtime"),
        (False, True),
        (False, True),
    ):
        name = f"case{len(cases)}"
        width = shape[-1]
        # A singleton normalized dimension also checks the zero-variance path.
        scale = np.linspace(-0.8, 1.3, width, dtype=np.float32)
        bias = np.linspace(-0.3, 0.4, width, dtype=np.float32)
        if bias_kind == "zero":
            bias.fill(0)
        runtime_scale = runtime_scale and width == 8
        runtime_bias = bias_kind == "runtime" and width == 8
        scale_name = "scale" if runtime_scale else name + "_scale"
        operands = [name + "_x", scale_name]
        initializers.append(
            numpy_helper.from_array(np.array(shape, np.int64), name + "_shape")
        )
        if not runtime_scale:
            initializers.append(numpy_helper.from_array(scale, scale_name))
        if bias_kind == "empty":
            operands.append("")
        elif bias_kind not in ("omitted", "empty"):
            bias_name = "bias" if runtime_bias else name + "_bias"
            operands.append(bias_name)
            if not runtime_bias:
                initializers.append(numpy_helper.from_array(bias, bias_name))
        nodes += [
            helper.make_node("Reshape", ["x", name + "_shape"], [name + "_x"]),
            helper.make_node(
                "LayerNormalization",
                operands,
                [name],
                axis=-1 if negative_axis else len(shape) - 1,
                epsilon=1e-5,
                stash_type=1,
            ),
        ]
        info.append(
            helper.make_tensor_value_info(name + "_x", TensorProto.FLOAT, shape)
        )
        outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        cases.append((name, shape, bias_kind, runtime_scale, runtime_bias, scale, bias))
    model = helper.make_model(
        helper.make_graph(
            nodes, "layer_normalization", inputs, outputs, initializers, value_info=info
        ),
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=10,
    )
    onnx.checker.check_model(model)
    return model, cases


def reference(feed, cases):
    results = {}
    for name, shape, bias_kind, runtime_scale, runtime_bias, scale, bias in cases:
        x = feed["x"].reshape(shape).astype(np.float64)
        centered = x - x.mean(axis=-1, keepdims=True)
        y = centered / np.sqrt(
            (centered * centered).mean(axis=-1, keepdims=True) + 1e-5
        )
        y *= feed["scale"] if runtime_scale else scale
        if bias_kind not in ("omitted", "empty"):
            y += feed["bias"] if runtime_bias else bias
        results[name] = y.astype(np.float32)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(work))
    env["PATH"] = str(Path(os.sys.executable).parent) + os.pathsep + env["PATH"]
    model, cases = fixtures()
    source = work / "layer_normalization.onnx"
    onnx.save(model, source)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    # Compare against the original operators. Some ORT optimizer versions
    # crash on repeated normalization nodes with an empty optional input.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    # ORT rejects a normalized extent of one. Keep those valid ONNX cases in
    # conversion/runtime testing, using the independent float64 reference below.
    ort_model = Extractor(model).extract_model(
        [v.name for v in model.graph.input],
        [name for name, shape, *_ in cases if shape[-1] > 1],
    )
    session = ort.InferenceSession(
        ort_model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    tests = []
    for seed, kind in [
        (13, "random"),
        (37, "random"),
        (59, "random"),
        (13, "zero"),
        (13, "constant"),
        (13, "small"),
    ]:
        rng = np.random.default_rng(seed)
        feed = {
            item.name: rng.normal(0, 0.5, item.shape).astype(np.float32)
            for item in session.get_inputs()
        }
        if kind == "zero":
            feed["x"].fill(0)
        elif kind == "constant":
            feed["x"].fill(2)
        elif kind == "small":
            feed["x"] *= np.float32(1e-4)
        independent = reference(feed, cases)
        expected = dict(independent)
        expected.update(
            zip([v.name for v in session.get_outputs()], session.run(None, feed))
        )
        for name in expected:
            np.testing.assert_allclose(
                expected[name], independent[name], rtol=3e-5, atol=3e-6
            )
        tests.append((feed, expected, independent))
    comparisons = 0
    for layout, optimize in itertools.product(
        ("legacy", "experimental"), (False, True)
    ):
        target = work / f"{layout}.{int(optimize)}.tflite"
        with target.with_suffix(".log").open("w") as log:
            subprocess.run(
                [
                    str(args.converter.resolve()),
                    str(source),
                    "-o",
                    str(target),
                    "--layout-mode",
                    layout,
                    "--optimize-tfl" if optimize else "--no-optimize-tfl",
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        flatbuffer = schema.Model.GetRootAsModel(target.read_bytes(), 0)
        assert flatbuffer.SubgraphsLength() == 1
        forbidden = {
            schema.BuiltinOperator.CUSTOM,
            schema.BuiltinOperator.WHILE,
            schema.BuiltinOperator.IF,
        }
        assert all(
            flatbuffer.OperatorCodes(i).BuiltinCode() not in forbidden
            for i in range(flatbuffer.OperatorCodesLength())
        )
        for delegate in (False, True):
            resolver = tf.lite.experimental.OpResolverType
            runtime = tf.lite.Interpreter(
                model_path=str(target),
                num_threads=1,
                experimental_op_resolver_type=(
                    resolver.AUTO
                    if delegate
                    else resolver.BUILTIN_WITHOUT_DEFAULT_DELEGATES
                ),
            )
            run = runtime.get_signature_runner("serving_default")
            for feed, expected, independent in tests:
                adapted = dict(feed)
                if layout == "legacy":
                    adapted["x"] = np.ascontiguousarray(feed["x"].transpose(0, 2, 3, 1))
                actual = run(**adapted)
                for name in expected:
                    value = actual[name]
                    if layout == "legacy" and value.ndim == 4:
                        value = value.transpose(0, 3, 1, 2)
                    assert value.shape == expected[name].shape
                    assert value.dtype == expected[name].dtype == np.float32
                    np.testing.assert_allclose(
                        value,
                        expected[name],
                        rtol=3e-5,
                        atol=3e-6,
                        err_msg=f"{target.name} {name}",
                    )
                    np.testing.assert_allclose(
                        value, independent[name], rtol=3e-5, atol=3e-6
                    )
                    comparisons += 1
        print("PASS", target.name, flush=True)
    print(f"PASS: {len(cases)} configurations, {comparisons} output comparisons")
    print(
        f"References: {len(session.get_outputs())} configurations checked with "
        "ONNX Runtime; all configurations checked with independent float64 arithmetic"
    )


if __name__ == "__main__":
    main()

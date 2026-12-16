#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 FlashUnlimited2019.

"""Check partial and fully observed static splits in exported FlatBuffers."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema


def fixtures():
    inputs, nodes, constants, outputs = [], [], [], []
    expected_slices = 0

    def add(rank, axis, widths, live, implicit=False):
        nonlocal expected_slices
        name = f"x{len(inputs)}"
        shape = [2] * rank
        shape[axis] = sum(widths)
        inputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, shape))
        parts = [f"{name}_part{i}" for i in range(len(widths))]
        args, attrs = [name], {"axis": axis}
        if implicit:
            attrs["num_outputs"] = len(parts)
        else:
            args.append(name + "_sizes")
            constants.append(
                numpy_helper.from_array(np.array(widths, np.int64), args[1])
            )
        nodes.append(helper.make_node("Split", args, parts, **attrs))
        if len(live) != len(parts):
            expected_slices += len(live)

        def expose(output, i):
            result = shape.copy()
            result[axis] = widths[i]
            outputs.append(
                helper.make_tensor_value_info(output, TensorProto.FLOAT, result)
            )

        for i in live:
            expose(parts[i], i)
        # The same partition is both externally visible and used internally.
        nodes.append(helper.make_node("Neg", [parts[live[-1]]], [name + "_neg"]))
        expose(name + "_neg", live[-1])

    for rank in range(1, 6):
        for axis in range(rank):
            add(rank, axis, [2, 2, 2], [axis % 3])
            add(rank, axis - rank, [1, 3, 2, 1], [3, 1])
    add(4, 1, [2, 2], [1], implicit=True)
    add(3, -1, [1] * 9 + [2], [9, 0])
    add(2, 0, [1, 1], [1, 0])
    add(3, 1, [1, 2, 3], [0, 2, 1])
    # All partitions have consumers until LiteRT folds a multiply by zero.
    # Exercise both opcodes and an interior gap in the final exported graph.
    constants.append(numpy_helper.from_array(np.zeros((1, 2), np.float32), "zero"))
    for name, widths in (("equal", [2, 2, 2]), ("unequal", [2, 2, 3])):
        inputs.append(
            helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, sum(widths)])
        )
        constants.append(
            numpy_helper.from_array(np.array(widths, np.int64), name + "_sizes")
        )
        a, b, c = (name + suffix for suffix in ("_a", "_b", "_c"))
        nodes.extend(
            [
                helper.make_node("Split", [name, name + "_sizes"], [a, b, c], axis=1),
                helper.make_node("Mul", [b, "zero"], [name + "_mul"]),
                helper.make_node("Add", [a, name + "_mul"], [name + "_sum"]),
            ]
        )
        outputs.append(
            helper.make_tensor_value_info(name + "_sum", TensorProto.FLOAT, [1, 2])
        )
        outputs.append(
            helper.make_tensor_value_info(c, TensorProto.FLOAT, [1, widths[-1]])
        )
    graph = helper.make_graph(nodes, "partitions", inputs, outputs, constants)
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10
    )
    onnx.checker.check_model(model)
    return model, expected_slices


def check_structure(path, expected_slices, optimize):
    model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    graph = model.Subgraphs(0)
    codes = schema.BuiltinOperator
    used = set(graph.OutputsAsNumpy())
    counts = Counter()
    partitions = set()
    for i in range(graph.OperatorsLength()):
        op = graph.Operators(i)
        used.update(op.InputsAsNumpy())
        code = model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()
        counts[code] += 1
        if code in (codes.SPLIT, codes.SPLIT_V):
            partitions.update(op.OutputsAsNumpy())
    assert not partitions - used, partitions - used
    assert (
        counts[codes.SPLIT] == counts[codes.SPLIT_V] == (1 if optimize else 2)
    ), counts
    assert counts[codes.SLICE] == expected_slices + (4 if optimize else 0), counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    model, expected_slices = fixtures()
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    tests = []
    for seed in (13, 37, 59):
        rng = np.random.default_rng(seed)
        feed = {
            x.name: rng.normal(size=x.shape).astype("f") for x in session.get_inputs()
        }
        tests.append(
            (
                feed,
                dict(
                    zip((v.name for v in model.graph.output), session.run(None, feed))
                ),
            )
        )

    with tempfile.TemporaryDirectory(dir=args.work_dir) as temp:
        source = Path(temp) / "partitions.onnx"
        onnx.save(model, source)
        for layout, optimize, offsets in product(
            ("legacy", "experimental"), (False, True), (False, True)
        ):
            target = Path(temp) / f"{layout}-{optimize}-{offsets}.tflite"
            result = subprocess.run(
                [
                    sys.executable,
                    str(args.converter.resolve()),
                    str(source),
                    "-o",
                    str(target),
                    "--layout-mode",
                    layout,
                    "--optimize-tfl" if optimize else "--no-optimize-tfl",
                    "--use-buffer-offset" if offsets else "--no-use-buffer-offset",
                ],
                text=True,
                capture_output=True,
            )
            if result.returncode:
                raise RuntimeError(result.stderr)
            check_structure(target, expected_slices, optimize)
            resolver = tf.lite.experimental.OpResolverType
            for kind in (resolver.AUTO, resolver.BUILTIN_WITHOUT_DEFAULT_DELEGATES):
                runtime = tf.lite.Interpreter(
                    model_path=str(target), experimental_op_resolver_type=kind
                )
                run = runtime.get_signature_runner("serving_default")
                for feed, expected in tests:
                    values = {
                        k: (
                            np.ascontiguousarray(v.transpose(0, 2, 3, 1))
                            if layout == "legacy" and v.ndim == 4
                            else v
                        )
                        for k, v in feed.items()
                    }
                    actual = run(**values)
                    assert actual.keys() == expected.keys()
                    for name, value in actual.items():
                        if layout == "legacy" and value.ndim == 4:
                            value = value.transpose(0, 3, 1, 2)
                        np.testing.assert_array_equal(
                            value, expected[name], err_msg=name
                        )
            print(
                f"PASS: {layout}, optimize={optimize}, offsets={offsets}, {len(model.graph.output)} outputs"
            )


if __name__ == "__main__":
    main()

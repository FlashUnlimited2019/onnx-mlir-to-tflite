# SPDX-License-Identifier: Apache-2.0

"""Exercise GridSample lookup paths, fallback and exported tensor ranks."""

import argparse
import itertools
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper
from tensorflow.lite.python import schema_py_generated as schema


def fixture(
    opset,
    kind,
    align,
    height=4,
    width=6,
    oh=9,
    ow=7,
    batch=2,
    mode="linear",
    padding="zeros",
    channels=3,
):
    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    inputs = [info("feat", [batch, channels, height, width])]
    constants = []
    nodes = []
    grid_name = "grid"
    if kind in ("runtime", "small_output"):
        inputs.append(info("grid", [batch, oh, ow, 2]))
    elif kind in (
        "clip",
        "wide_clip",
        "min_only",
        "large_map",
        "tanh",
        "sigmoid",
        "scaled",
    ):
        inputs.append(info("grid", [batch, oh, ow, 2]))
        grid_name = "coordinates"
        if kind in ("clip", "wide_clip", "min_only", "large_map"):
            bound = 1.5 if kind == "wide_clip" else 1.0
            bounds = [(-bound, "low")]
            if kind != "min_only":
                bounds.append((bound, "high"))
            constants.extend(
                numpy_helper.from_array(np.array(x, dtype=np.float32), name)
                for x, name in bounds
            )
            nodes.append(
                helper.make_node(
                    "Clip", ["grid"] + [name for _, name in bounds], [grid_name]
                )
            )
        else:
            nodes.append(
                helper.make_node(
                    "Sigmoid" if kind == "sigmoid" else "Tanh", ["grid"], ["bounded"]
                )
            )
            if kind == "scaled":
                nodes.append(
                    helper.make_node("Add", ["bounded", "bounded"], [grid_name])
                )
            else:
                nodes.append(
                    helper.make_node(
                        "Transpose", ["bounded"], [grid_name], perm=[0, 2, 1, 3]
                    )
                )
                oh, ow = ow, oh
    else:
        # Unequally spaced, non-monotonic axes; do not infer a regular resize.
        limit = 1.0 if align else 0.6
        x = np.linspace(-limit, limit, ow, dtype=np.float32)
        y = np.linspace(limit, -limit, oh, dtype=np.float32)
        x[1] = x[3]
        grid = np.stack(np.meshgrid(x, y), axis=-1)[None].repeat(batch, axis=0)
        if kind == "different_batch":
            grid[1, :, -1, 0] = 0.25
        elif kind == "coupled":
            grid[:, -1, -1, 1] = 0.125
        elif kind == "outside":
            grid[:, :, -1, 0] = 1.25
        constants.append(numpy_helper.from_array(grid, "grid"))
    op = helper.make_node(
        "GridSample",
        ["feat", grid_name],
        ["result"],
        mode="bilinear" if opset == 16 else mode,
        padding_mode=padding,
        align_corners=align,
    )
    graph = helper.make_graph(
        nodes + [op],
        "sampling",
        inputs,
        [info("result", [batch, channels, oh, ow])],
        constants,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=9
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def check_structure(path, kind):
    model = schema.Model.GetRootAsModel(path.read_bytes(), 0)
    assert model.SubgraphsLength() == 1
    graph = model.Subgraphs(0)
    for i in range(graph.TensorsLength()):
        t = graph.Tensors(i)
        assert t.ShapeLength() <= 4, (path, i, t.ShapeAsNumpy())
    codes = Counter(
        model.OperatorCodes(graph.Operators(i).OpcodeIndex()).BuiltinCode()
        for i in range(graph.OperatorsLength())
    )
    op = schema.BuiltinOperator
    assert not codes[op.CUSTOM]
    if kind in ("clip", "tanh", "sigmoid"):
        assert codes[op.GATHER] and not codes[op.GATHER_ND], (path, codes)
        assert not codes[op.FLOOR_MOD] and not codes[op.WHILE]
    elif kind in ("runtime", "separable"):
        # A singleton source axis can share both gathers after LiteRT CSE.
        assert 1 <= codes[op.GATHER] <= 4 and not codes[op.GATHER_ND], (path, codes)
        assert codes[op.PAD] == (kind == "runtime")
        assert not codes[op.RESIZE_BILINEAR]
    else:
        assert codes[op.GATHER_ND], (path, codes)


def test_inputs(session):
    rng = np.random.default_rng(2914)
    inputs = session.get_inputs()
    for case in ("random", "boundary", "distant"):
        feat = rng.standard_normal(inputs[0].shape).astype(np.float32)
        feat[1:] += 5  # Make accidental cross-batch reads visible.
        feed = {"feat": feat}
        if len(inputs) == 2:
            shape = inputs[1].shape
            if case == "boundary":
                grid = rng.choice(
                    [-1.2, -1.01, -1, -0.99, 0, 0.99, 1, 1.01, 1.2], shape
                )
            else:
                extent = 100 if case == "distant" else 1.5
                grid = rng.uniform(-extent, extent, shape)
            feed["grid"] = grid.astype(np.float32)
        yield feed, session.run(None, feed)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    sessions = ort.SessionOptions()
    sessions.intra_op_num_threads = 1
    cases = [
        (16, "runtime", 1),
        (20, "runtime", 0),
        (16, "runtime", 1, 1, 1),
        (20, "runtime", 0, 2, 4, 16, 2, 1),
        (16, "runtime", 1, 3, 2, 1, 24, 3),
        (16, "separable", 1),
        (20, "separable", 0),
        (16, "separable", 1, 1, 5),
        (20, "separable", 0, 4, 4, 4, 4, 1),
        (16, "different_batch", 1),
        (16, "coupled", 1),
        (16, "outside", 0),
        (16, "small_output", 1, 12, 10, 2, 2),
        (20, "large_map", 0, 96, 128, 2, 3, 1, "cubic", "reflection"),
        (20, "wide_clip", 0, 5, 6, 3, 2, 2, "nearest", "reflection"),
        (20, "scaled", 1, 4, 3, 2, 3, 2, "linear", "reflection"),
        (20, "tanh", 0, 4, 5, 2, 3, 2, "cubic", "border"),
        (20, "sigmoid", 1, 4, 5, 2, 3, 2, "linear", "reflection"),
        (20, "min_only", 1, 4, 5, 2, 3, 2, "nearest", "reflection"),
        (20, "clip", 0, 1, 1, 1, 1, 1, "cubic", "reflection", 1),
        (20, "clip", 0, 2, 3, 1, 4, 1, "nearest", "zeros", 1),
        (20, "clip", 1, 2, 3, 4, 1, 3, "linear", "border", 1),
        (20, "small_output", 0, 4, 5, 3, 2, 2, "cubic", "reflection"),
    ]
    # Clip provides exact endpoints and half-pixel ties independently of
    # differences in activation kernels between the two runtimes.
    cases.extend(
        (20, "clip", align, h, w, 5, 7, 2, mode, padding)
        for mode, padding, align, (h, w) in itertools.product(
            ("nearest", "linear", "cubic"),
            ("zeros", "border", "reflection"),
            (0, 1),
            ((5, 4), (1, 2)),
        )
    )
    count = 0
    for i, case in enumerate(cases):
        src = args.work_dir / f"sampling_{i}.onnx"
        onnx.save(fixture(*case), src)
        session = ort.InferenceSession(
            str(src), sessions, providers=["CPUExecutionProvider"]
        )
        tests = list(test_inputs(session))
        for layout, optimize in itertools.product(
            ("legacy", "experimental"), (True, False)
        ):
            path = args.work_dir / f"sampling_{i}_{layout}_{optimize}.tflite"
            cmd = [
                str(args.converter.resolve()),
                str(src),
                "-o",
                str(path),
                "--layout-mode",
                layout,
            ]
            if not optimize:
                cmd.append("--no-optimize-tfl")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"{cmd}: {result.stdout}\n{result.stderr}")
            check_structure(path, case[1])
            for resolver in (
                tf.lite.experimental.OpResolverType.AUTO,
                tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            ):
                interpreter = tf.lite.Interpreter(
                    model_path=str(path),
                    num_threads=1,
                    experimental_op_resolver_type=resolver,
                )
                runner = interpreter.get_signature_runner("serving_default")
                for feed, expected in tests:
                    if layout == "legacy":
                        feed = {
                            k: v.transpose(0, 2, 3, 1).copy() for k, v in feed.items()
                        }
                    actual = runner(**feed)["result"]
                    if layout == "legacy":
                        actual = actual.transpose(0, 3, 1, 2)
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-5, atol=1e-5, err_msg=str(path)
                    )
                    count += 1
                if case[1] in ("clip", "sigmoid", "tanh"):
                    # No numeric contract for NaN, but it must not generate
                    # invalid gather addresses, even with delegates disabled.
                    runner(feat=feed["feat"], grid=np.full_like(feed["grid"], np.nan))
    print(f"PASS: {len(cases)} sampling cases, {count} output comparisons")


if __name__ == "__main__":
    main()

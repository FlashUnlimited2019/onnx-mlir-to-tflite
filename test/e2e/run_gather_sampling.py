# SPDX-License-Identifier: Apache-2.0

"""Check weighted row sampling, group packing and integer bounds end to end."""

import argparse
import itertools
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper


def model(case, groups):
    nodes, inputs, outputs, initializers = [], [], [], []
    c, h, w = (4, 4, 4) if case in ("equal_extents", "swapped") else (3, 3, 4)
    d = 1 if groups == 1 else 2
    n = d * h * w
    rng = np.random.default_rng(73)
    feed = {}

    def const(a, kind=np.int64):
        name = f"k{len(initializers)}"
        initializers.append(numpy_helper.from_array(np.asarray(a, dtype=kind), name))
        return name

    def node(op, *xs, count=1, **attrs):
        ys = [f"v{len(nodes)}_{i}" for i in range(count)]
        nodes.append(helper.make_node(op, xs, ys, **attrs))
        return ys[0] if count == 1 else ys

    def view(x, *dims):
        return node("Reshape", x, const(dims))

    def input_value(name, data):
        feed[name] = data
        inputs.append(
            helper.make_tensor_value_info(
                name, helper.np_dtype_to_tensor_dtype(data.dtype), data.shape
            )
        )
        return name

    def output(x, dims):
        outputs.append(helper.make_tensor_value_info(x, TensorProto.FLOAT, dims))

    def features(name):
        channels = c * groups
        x = input_value(name, rng.normal(size=(1, channels, h, w)).astype("f"))
        y = node(
            "Conv",
            x,
            const(np.eye(channels)[:, :, None, None], np.float32),
            kernel_shape=[1, 1],
        )
        return [y] if groups == 1 else node("Split", y, count=groups, axis=1)

    def index(name):
        x = input_value(
            name, rng.integers(-4, 2 * (h + 2) * (w + 2), size=(1, n), dtype=np.int64)
        )
        if case == "negative":
            feed[name][0, :3] = [-1, -(h + 2) * (w + 2), 0]
            feed[name][0, 3:] = 0
            return view(x, n)
        feed[name][0, :2] = [np.iinfo(np.int64).min, np.iinfo(np.int64).max]
        lo, hi = const(0), const((h + 2) * (w + 2) - 1)
        low = node("Less", x, lo)
        if case == "shared_mask":
            outputs.append(helper.make_tensor_value_info(low, TensorProto.BOOL, [1, n]))
        y = node("Where", low, lo, x)
        y = node("Where", node("Greater", y, hi), hi, y)
        y = view(y, n)
        return node("Cast", y, to=TensorProto.INT32) if groups == 2 else y

    def weight(name):
        x = input_value(name, rng.normal(size=(1, h, d * w)).astype("f"))
        y = node("Mul", view(x, 1, n), const(0.5, np.float32))
        if case == "side_weight":
            output(y, [1, n])
        return view(y, 1, 1, n)

    right = features("right")
    left = features("left") if groups > 1 else []
    idx = [index("a"), index("b")]
    weights = [weight("p"), weight("q")]
    parts = []
    for i, source in enumerate(right):
        pads = [0, 0, 1, 1, 0, 0, 1, 1]
        if case == "padding" and i:
            pads[2], pads[6] = 0, 2
        fill = 1.25 if case == "fill" and i else 0.0
        padded = node("Pad", source, const(pads), const(fill, np.float32))
        if case == "swapped" and i:
            # Equal extents must not hide a different spatial traversal.
            padded = node("Transpose", padded, perm=[0, 1, 3, 2])
        table = view(padded, 1, c, (h + 2) * (w + 2))
        if case == "side_table" and i == 0:
            output(table, [1, c, (h + 2) * (w + 2)])
        terms = []
        for j in range(2):
            k = 1 - j if case == "indices" and i else j
            z = 1 - j if case == "weights" and i else j
            g = node("Gather", table, idx[k], axis=2)
            if case == "side_gather" and i == j == 0:
                output(g, [1, c, n])
            terms.append(node("Mul", g, weights[z]))
            if case == "side_view" and i == j == 0:
                output(weights[z], [1, 1, n])
        if case == "order" and i:
            terms.reverse()
        sampled = node("Add", *terms)
        if groups == 1:
            parts.append(view(sampled, 1, c, h, w))
        else:
            lhs = left[-1 - i] if case == "left_order" else left[i]
            prod = node("Mul", view(lhs, c, 1, h, w), view(sampled, c, d, h, w))
            if case == "side_product" and i == 0:
                output(prod, [c, d, h, w])
            m = node("ReduceMean", prod, axes=[0], keepdims=0)
            parts.append(view(m, 1, d, h, w))
    if case == "reverse":
        parts.reverse()
    result = parts[0] if groups == 1 else node("Concat", *parts, axis=1)
    width = c if groups == 1 else groups * d
    out = node(
        "Conv",
        result,
        const(np.eye(width)[:, :, None, None], np.float32),
        kernel_shape=[1, 1],
    )
    output(out, [1, width, h, w])
    graph = helper.make_graph(nodes, "sampling", inputs, outputs, initializers)
    m = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9
    )
    onnx.checker.check_model(m, full_check=True)
    return m, feed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converter", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    resolver = tf.lite.experimental.OpResolverType
    cases = [
        ("row", 1),
        ("equal_extents", 1),
        ("side_table", 1),
        ("side_view", 1),
        ("shared_mask", 1),
        ("side_weight", 1),
        ("negative", 1),
        ("packed", 2),
        ("packed", 3),
    ]
    cases.extend(
        (name, 2)
        for name in (
            "reverse",
            "left_order",
            "swapped",
            "padding",
            "fill",
            "weights",
            "indices",
            "order",
            "side_gather",
            "side_table",
            "side_product",
        )
    )
    count = 0
    for case, groups in cases:
        m, feed = model(case, groups)
        src = args.work_dir / f"{case}_{groups}.onnx"
        onnx.save(m, src)
        session = ort.InferenceSession(
            str(src), opts, providers=["CPUExecutionProvider"]
        )
        expected = dict(
            zip([v.name for v in session.get_outputs()], session.run(None, feed))
        )
        for mode, optimize in itertools.product(
            ("legacy", "experimental"), (False, True)
        ):
            dst = args.work_dir / f"{src.stem}_{mode}_{optimize}.tflite"
            cmd = [args.converter.resolve(), src, "-o", dst, "--layout-mode", mode]
            if not optimize:
                cmd.append("--no-optimize-tfl")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"{cmd}: {result.stdout}\n{result.stderr}")

            def physical(x):
                if mode == "legacy" and x.ndim == 4:
                    return x.transpose(0, 2, 3, 1).copy()
                return x

            for backend in (resolver.AUTO, resolver.BUILTIN_WITHOUT_DEFAULT_DELEGATES):
                rt = tf.lite.Interpreter(
                    model_path=str(dst),
                    num_threads=1,
                    experimental_op_resolver_type=backend,
                )
                ops = rt._get_ops_details()
                ranks = {v["index"]: len(v["shape"]) for v in rt.get_tensor_details()}
                assert max(ranks.values()) <= 4, dst
                names = [o["op_name"] for o in ops]
                merged = case == "packed"
                assert names.count("MEAN") == (
                    0 if groups == 1 else 1 if merged else groups
                ), dst
                assert names.count("GATHER") == (2 if merged else 2 * groups), dst
                if not optimize:
                    rows = merged or (
                        groups == 1 and case not in ("side_table", "side_view")
                    )
                    for op in ops:
                        if op["op_name"] == "GATHER":
                            assert ranks[op["inputs"][0]] == (2 if rows else 3), dst
                    if case in ("negative", "shared_mask"):
                        assert "SELECT_V2" in names, dst
                    else:
                        assert "LESS" not in names and "SELECT_V2" not in names, dst
                        assert (
                            names.count("MAXIMUM") == names.count("MINIMUM") == 2
                        ), dst
                run = rt.get_signature_runner("serving_default")
                actual = run(**{k: physical(x) for k, x in feed.items()})
                assert actual.keys() == expected.keys()
                for k, x in expected.items():
                    assert actual[k].shape == physical(x).shape, (dst, k)
                    assert actual[k].dtype == x.dtype, (dst, k)
                    np.testing.assert_allclose(
                        actual[k],
                        physical(x),
                        rtol=1e-5,
                        atol=1e-6,
                        err_msg=f"{dst}: {k}",
                    )
                count += 1
    print(f"PASS: {count} sampling comparisons")


if __name__ == "__main__":
    main()

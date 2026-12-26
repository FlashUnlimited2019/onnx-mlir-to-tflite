# SPDX-License-Identifier: Apache-2.0

"""Check rank-four ReduceMean axis mapping and output ordering in both layouts."""

import argparse
import itertools
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper


def make_model(shape, opset):
    def info(name, dims):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, dims)

    nodes, outputs, constants = [], [], []
    # All nonempty axis subsets, with both keepdims settings. Reverse the
    # order and mix positive/negative indices to exercise normalization.
    for mask, keep in itertools.product(range(1, 16), (0, 1)):
        reduced = [i for i in range(4) if mask & (1 << i)]
        axes = [i - 4 if i % 2 else i for i in reversed(reduced)]
        name = f"mean_{mask}_{keep}"
        dims = [
            1 if i in reduced else d
            for i, d in enumerate(shape)
            if keep or i not in reduced
        ]
        outputs.append(info(name, dims))
        inputs, attrs = ["x"], {"keepdims": keep}
        if opset < 18:
            attrs["axes"] = axes
        else:
            inputs.append(name + "_axes")
            constants.append(
                numpy_helper.from_array(np.array(axes, np.int64), inputs[1])
            )
        nodes.append(helper.make_node("ReduceMean", inputs, [name], **attrs))
    graph = helper.make_graph(
        nodes, "reductions", [info("x", shape)], outputs, constants
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=9
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converter", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    resolvers = tf.lite.experimental.OpResolverType
    count = 0
    for shape, opset in itertools.product(
        [(2, 5, 3, 4), (2, 3, 3, 3), (1, 1, 7, 1), (1, 64, 30, 40)], (13, 18)
    ):
        src = args.work_dir / f"reduce_{opset}_{'_'.join(map(str, shape))}.onnx"
        onnx.save(make_model(shape, opset), src)
        session = ort.InferenceSession(
            str(src), options, providers=["CPUExecutionProvider"]
        )
        x = rng.uniform(-1, 1, shape).astype(np.float32)
        expected = dict(
            zip([v.name for v in session.get_outputs()], session.run(None, {"x": x}))
        )
        for mode, optimize in itertools.product(
            ("legacy", "experimental"), (True, False)
        ):
            dst = args.work_dir / f"{src.stem}_{mode}_{optimize}.tflite"
            cmd = [args.converter.resolve(), src, "-o", dst, "--layout-mode", mode]
            if not optimize:
                cmd.append("--no-optimize-tfl")
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(f"{cmd}: {result.stdout}\n{result.stderr}")
            for resolver in (
                resolvers.AUTO,
                resolvers.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            ):
                interpreter = tf.lite.Interpreter(
                    model_path=str(dst),
                    num_threads=1,
                    experimental_op_resolver_type=resolver,
                )
                run = interpreter.get_signature_runner("serving_default")
                outputs = run(
                    x=x.transpose(0, 2, 3, 1).copy() if mode == "legacy" else x
                )
                assert outputs.keys() == expected.keys()
                for name, y in outputs.items():
                    ref = expected[name]
                    if mode == "legacy" and ref.ndim == 4:
                        ref = ref.transpose(0, 2, 3, 1)
                    assert y.shape == ref.shape, (dst, name, y.shape, ref.shape)
                    np.testing.assert_allclose(
                        y, ref, atol=1e-5, rtol=1e-5, err_msg=f"{dst}: {name}"
                    )
                    count += 1
    print(f"PASS: {count} ReduceMean output comparisons")


if __name__ == "__main__":
    main()

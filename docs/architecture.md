<!-- SPDX-License-Identifier: Apache-2.0 -->

# Architecture

## Overview

This project extends ONNX-MLIR with a static ONNX-to-TFLite compiler pipeline.
It combines project-specific graph optimization, layout-aware lowering, and
operator legalization with complementary TensorFlow/LiteRT optimization and
verified FlatBuffer export.

The pipeline has four main stages: ONNX import, optimizing ONNX-to-TFL
compilation, optional additional TFL optimization, and verified export.

```mermaid
flowchart TD
    A["ONNX model"] -->|"onnx-mlir --EmitONNXIR"| B["ONNX Dialect MLIR"]
    B -->|"onnx-mlir-opt --convert-onnx-to-tfl"| C["Optimized TFL Dialect MLIR<br/>Project-specific graph and layout optimizations"]
    C -->|"litert-opt: additional optimization, enabled by default"| D["Further-optimized TFL Dialect MLIR"]
    D --> E["TensorFlow flatbuffer_translate"]
    C -->|"Skip optional optimization"| E
    E --> F["Native TFLite FlatBuffer<br/>Builtin operators only"]
```

The project's own compiler optimizations run before `litert-opt` and do not
depend on enabling it. The `--no-optimize-tfl` driver option selects the bypass
path: it preserves project-specific optimizations and sends the compiler's
TFL IR directly to `flatbuffer_translate`. It is not an exporter option.

The pipeline does not construct a TensorFlow graph, Keras model, or SavedModel.
It also does not fall back to Select TF, Flex, or custom operators.

## Tool and ABI boundary

ONNX-MLIR and TensorFlow are built from different LLVM/MLIR revisions. MLIR's
C++ APIs, registered type and operation identifiers, generated ODS classes,
and LLVM support libraries do not provide a stable cross-revision ABI. Linking
both compiler stacks into one process would therefore be unsafe.

The implementation keeps each stack in a separate executable and uses textual
TFL Dialect MLIR as the boundary between them. The ONNX-MLIR side produces the
textual IR; TensorFlow reparses it using its authoritative TFL Dialect classes,
verifiers, and FlatBuffer exporter. An incompatible syntax or verifier change
fails at this explicit boundary.

## Stage responsibilities

### ONNX import

The upstream ONNX-MLIR importer reads the ONNX protobuf and creates ONNX
Dialect MLIR. Existing shape inference, canonicalization, and importer
decomposition are reused where applicable.

### Optimizing ONNX-to-TFL compilation

`onnx-mlir-opt --convert-onnx-to-tfl` uses MLIR Dialect Conversion with a type
converter, operation conversion patterns, and a full-conversion target. ONNX
operations are illegal after this stage, so an unsupported operation or
configuration causes conversion to fail instead of remaining in the output.

This stage combines graph rewrites, layout analysis, lowering patterns, and
post-lowering structural optimization. Its responsibilities include:

- selecting builtin TFL operations or equivalent builtin compositions;
- preserving ONNX broadcasting, axis, padding, and reduction semantics;
- adapting tensor and filter layouts to TFLite conventions;
- packing compatible projections and simplifying static indexing patterns;
- reducing eligible high-rank computations and eliminating redundant layout
  operations;
- rejecting unsupported types, shapes, ranks, attributes, and dynamic forms.

Rewrites are guarded by shape, type, layout, and semantic conditions; they are
not applied indiscriminately to every graph. The output is already optimized
TFL Dialect MLIR, even when the optional downstream stage is disabled.

See [compiler optimizations](compiler-optimizations.md) for transformations and
matching conditions, and the [operator support matrix](operator-support.md)
for accepted operator configurations.

### Complementary TFL optimization

TensorFlow/LiteRT optimization is optional and enabled by default. The driver
runs the following passes after TensorFlow has parsed the textual TFL IR:

```text
tfl-optimize-batch-matmul
  -> tfl-optimize
  -> canonicalize
  -> cse
  -> symbol-dce
```

These passes complement the project's compiler optimizations with TFL-specific
folding, fusion, canonicalization, and removal of redundant operations and
symbols. Their effect depends on the graph and matching conditions: running
the stage does not guarantee fewer operators or faster inference for every
model. Disabling it skips only this additional pass pipeline.

### Verified FlatBuffer export

TensorFlow's `flatbuffer_translate` serializes the verified TFL module with
builtin TFLite operations enabled and Select TF and custom operations disabled.
Large constant buffers can use TFLite buffer offsets when the ordinary
FlatBuffer representation is insufficient. The driver validates the exported
structure and inference signature mappings before publishing the model.

## Layout contract

The default `legacy` mode exposes rank-4 FP32 inputs and outputs in NHWC;
other boundaries retain their ONNX axis order. The `experimental` mode preserves
the original ONNX axis order of every graph input and output while optimizing
internal layouts independently. Convolution and pooling regions remain
channels-last, and constant filters are transformed at compile time to the
layouts required by their target operations.

Some rank-sensitive operations temporarily restore logical ONNX order or
collapse compatible static dimensions, then convert the result back to its
required representation. Experimental mode inserts boundary conversions where
needed to preserve the public ONNX-order interface. Legacy mode does not insert
entry or exit transposes solely to expose NCHW.

Detailed layout and convolution rules are defined in the
[layout policy](layout.md).

## Driver and artifact handling

The `onnx-to-tflite` driver discovers or accepts explicit paths to all required
executables, creates isolated intermediate files, propagates subprocess
failures, and publishes the destination atomically. Diagnostic options can
retain the imported ONNX IR, the TFL IR before and after optional LiteRT
optimization, and other intermediate artifacts. Intermediate filenames using
`unoptimized` mean "before the additional LiteRT stage," not "without
project-specific compiler optimizations."

Exported models include a `serving_default` inference signature. The driver
checks ONNX input/output names and their mappings to the main subgraph, and
normalizes the serialized signature entry order to match the main interface.
Signature calls bind tensors by name; the selected layout contract still
determines their axis order.

See the [model conversion guide](convert-model.md) for driver options,
diagnostics, and inference examples.

## Verification

A successful conversion includes several independent checks:

1. Per-pass MLIR verification during conversion and optional optimization,
   enabled by default through `--verify-each`.
2. Full legalization of all source ONNX operations.
3. TensorFlow parsing and verification of the generated TFL Dialect MLIR.
4. Validation of the `TFL3` FlatBuffer identifier.
5. Validation and ordering of inference signature names and tensor mappings.
6. Reverse translation of the FlatBuffer back to MLIR.

The driver publishes the output atomically only after the required checks
succeed. These checks establish structural validity, not numerical equivalence.
End-to-end numerical testing is separate: it runs ONNX and TFLite with
semantically equivalent inputs and compares corresponding outputs after
applying the selected boundary layout contract.

Regression tests cover lowering patterns, diagnostics, layouts, shapes, and
end-to-end numerical behavior, including optional optimization and runtime
delegate configurations where applicable. Performance should be measured on
the target runtime and hardware rather than inferred from operator counts.

## Scope

The compiler is designed primarily for statically shaped, ranked inference
graphs. Dynamic shapes, general control flow, arbitrary custom operators,
quantization, and other unsupported configurations remain outside the current
scope unless explicitly listed in the operator support matrix.

See [known limitations](known-limitations.md) for project-wide constraints and
the [build guide](build.md) for the pinned toolchains and repository-local
dependency layout.

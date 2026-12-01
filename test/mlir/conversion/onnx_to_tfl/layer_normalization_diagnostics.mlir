// SPDX-License-Identifier: Apache-2.0

// RUN: not onnx-mlir-opt --convert-onnx-to-tfl %s -split-input-file 2>&1 | FileCheck %s
// RUN: not onnx-mlir-opt --convert-onnx-to-tfl="layout-mode=experimental" %s -split-input-file 2>&1 | FileCheck %s

// An absent bias must not relax the supported input rank constraint.
module {
  func.func @unsupported_rank(%x: tensor<8xf32>, %scale: tensor<8xf32>) -> tensor<8xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %none) {axis = -1 : si64, epsilon = 1.0e-5 : f32, stash_type = 1 : si64} : (tensor<8xf32>, tensor<8xf32>, none) -> (tensor<8xf32>, none, none)
    return %y : tensor<8xf32>
  }
  "onnx.EntryPoint"() {func = @unsupported_rank} : () -> ()
}
// CHECK: error: ONNXToTFL LayerNormalization supports rank-2 through rank-5 last-axis normalization

// -----

// Present bias tensors must still match the supported parameter shape.
module {
  func.func @bad_bias_shape(%x: tensor<2x3x8xf32>, %scale: tensor<8xf32>, %bias: tensor<7xf32>) -> tensor<2x3x8xf32> {
    %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %bias) {axis = -1 : si64, epsilon = 1.0e-5 : f32, stash_type = 1 : si64} : (tensor<2x3x8xf32>, tensor<8xf32>, tensor<7xf32>) -> (tensor<2x3x8xf32>, none, none)
    return %y : tensor<2x3x8xf32>
  }
  "onnx.EntryPoint"() {func = @bad_bias_shape} : () -> ()
}
// CHECK: error: ONNXToTFL LayerNormalization supports rank-2 through rank-5 last-axis normalization

// -----

// Optional statistics outputs remain unsupported even with an absent bias.
module {
  func.func @used_statistics(%x: tensor<2x3x8xf32>, %scale: tensor<8xf32>) -> (tensor<2x3x8xf32>, tensor<2x3x1xf32>) {
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %none) {axis = -1 : si64, epsilon = 1.0e-5 : f32, stash_type = 1 : si64} : (tensor<2x3x8xf32>, tensor<8xf32>, none) -> (tensor<2x3x8xf32>, tensor<2x3x1xf32>, none)
    return %y, %mean : tensor<2x3x8xf32>, tensor<2x3x1xf32>
  }
  "onnx.EntryPoint"() {func = @used_statistics} : () -> ()
}
// CHECK: error: ONNXToTFL LayerNormalization supports rank-2 through rank-5 last-axis normalization

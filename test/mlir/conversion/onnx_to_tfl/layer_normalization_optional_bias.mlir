// SPDX-License-Identifier: Apache-2.0

// RUN: onnx-mlir-opt --convert-onnx-to-tfl --verify-each %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --convert-onnx-to-tfl="layout-mode=experimental" --verify-each %s -split-input-file | FileCheck %s

module {
  func.func @last_axis_no_bias(%x: tensor<2x3x8xf32>, %scale: tensor<8xf32>) -> tensor<2x3x8xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %none) {axis = -1 : si64, epsilon = 1.0e-5 : f32, stash_type = 1 : si64} : (tensor<2x3x8xf32>, tensor<8xf32>, none) -> (tensor<2x3x8xf32>, none, none)
    return %y : tensor<2x3x8xf32>
  }
  "onnx.EntryPoint"() {func = @last_axis_no_bias} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK: "tfl.mean"
// CHECK: "tfl.sub"
// CHECK: "tfl.mul"
// CHECK: "tfl.mean"
// CHECK: "tfl.add"
// CHECK: "tfl.rsqrt"
// CHECK: "tfl.mul"
// CHECK: "tfl.mul"
// CHECK-NOT: "tfl.add"
// CHECK: return

// -----

module {
  func.func @rank4_no_bias(%x: tensor<2x3x4x8xf32>, %scale: tensor<8xf32>) -> tensor<2x3x4x8xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %none) {axis = 3 : si64, epsilon = 1.0e-5 : f32, stash_type = 1 : si64} : (tensor<2x3x4x8xf32>, tensor<8xf32>, none) -> (tensor<2x3x4x8xf32>, none, none)
    return %y : tensor<2x3x4x8xf32>
  }
  "onnx.EntryPoint"() {func = @rank4_no_bias} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK: "tfl.rsqrt"
// CHECK: "tfl.mul"
// CHECK: "tfl.reshape"
// CHECK: "tfl.mul"
// CHECK-NOT: "tfl.add"
// CHECK: return

// -----

// The spatial-normalization internal form must also omit the bias update.
module {
  func.func @spatial_no_bias(%x: tensor<2x3x4x8xf32>, %scale: tensor<3x1x1xf32>) -> tensor<2x3x4x8xf32> {
    %none = "onnx.NoValue"() {value} : () -> none
    %y, %mean, %inv = "onnx.LayerNormalization"(%x, %scale, %none) {axis = 2 : si64, epsilon = 1.0e-5 : f32, stash_type = 1 : si64} : (tensor<2x3x4x8xf32>, tensor<3x1x1xf32>, none) -> (tensor<2x3x4x8xf32>, none, none)
    return %y : tensor<2x3x4x8xf32>
  }
  "onnx.EntryPoint"() {func = @spatial_no_bias} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK: "tfl.rsqrt"
// CHECK: "tfl.mul"
// CHECK: "tfl.reshape"
// CHECK: "tfl.mul"
// CHECK-NOT: "tfl.add"
// CHECK: return

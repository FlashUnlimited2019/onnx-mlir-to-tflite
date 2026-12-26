// SPDX-License-Identifier: Apache-2.0

// RUN: onnx-mlir-opt --convert-onnx-to-tfl --verify-each %s -split-input-file | FileCheck %s

// A channel mean should consume the physical product directly.
module {
  func.func @channel_mean(%x: tensor<2x5x3x4xf32>) -> tensor<2x1x3x4xf32> {
    %p = "onnx.Mul"(%x, %x) : (tensor<2x5x3x4xf32>, tensor<2x5x3x4xf32>) -> tensor<2x5x3x4xf32>
    %y = "onnx.ReduceMeanV13"(%p) <{axes = [-3], keepdims = 1 : si64}> : (tensor<2x5x3x4xf32>) -> tensor<2x1x3x4xf32>
    return %y : tensor<2x1x3x4xf32>
  }
  "onnx.EntryPoint"() {func = @channel_mean} : () -> ()
}
// CHECK-LABEL: func.func @main(
// CHECK-DAG: %[[PRODUCT:.*]] = "tfl.mul"(%arg0, %arg0)
// CHECK-DAG: %[[AXIS:.*]] = arith.constant dense<3> : tensor<1xi32>
// CHECK: %[[MEAN:.*]] = "tfl.mean"(%[[PRODUCT]], %[[AXIS]]) {keep_dims = true} : (tensor<2x3x4x5xf32>, tensor<1xi32>) -> tensor<2x3x4x1xf32>
// CHECK: return %[[MEAN]] :

// -----

// Dropping N and C leaves H and W in logical order.
module {
  func.func @drop_batch_channels(%x: tensor<2x5x3x4xf32>) -> tensor<3x4xf32> {
    %axes = onnx.Constant dense<[0, -3]> : tensor<2xi64>
    %y = "onnx.ReduceMean"(%x, %axes) <{keepdims = 0 : si64, noop_with_empty_axes = 0 : si64}> : (tensor<2x5x3x4xf32>, tensor<2xi64>) -> tensor<3x4xf32>
    return %y : tensor<3x4xf32>
  }
  "onnx.EntryPoint"() {func = @drop_batch_channels} : () -> ()
}
// CHECK-LABEL: func.func @main(
// CHECK: %[[AXES:.*]] = arith.constant dense<[0, 3]> : tensor<2xi32>
// CHECK: %[[MEAN:.*]] = "tfl.mean"(%arg0, %[[AXES]]) {keep_dims = false}
// CHECK: return %[[MEAN]] : tensor<3x4xf32>

// -----

// Dropping W would leave N,H,C instead of N,C,H, even when H == C.
module {
  func.func @equal_extents(%x: tensor<2x3x3x4xf32>) -> tensor<2x3x3xf32> {
    %y = "onnx.ReduceMeanV13"(%x) <{axes = [-1], keepdims = 0 : si64}> : (tensor<2x3x3x4xf32>) -> tensor<2x3x3xf32>
    return %y : tensor<2x3x3xf32>
  }
  "onnx.EntryPoint"() {func = @equal_extents} : () -> ()
}
// CHECK-LABEL: func.func @main(
// CHECK: %[[NCHW:.*]] = "tfl.transpose"(%arg0,
// CHECK: "tfl.mean"(%[[NCHW]],

// -----

// Reducing both C and H in NHWC would reorder the accumulated values.
module {
  func.func @mixed_axes(%x: tensor<2x5x3x4xf32>) -> tensor<2x1x1x4xf32> {
    %y = "onnx.ReduceMeanV13"(%x) <{axes = [1, 2], keepdims = 1 : si64}> : (tensor<2x5x3x4xf32>) -> tensor<2x1x1x4xf32>
    return %y : tensor<2x1x1x4xf32>
  }
  "onnx.EntryPoint"() {func = @mixed_axes} : () -> ()
}
// CHECK-LABEL: func.func @main(
// CHECK: %[[NCHW:.*]] = "tfl.transpose"(%arg0,
// CHECK: "tfl.mean"(%[[NCHW]],

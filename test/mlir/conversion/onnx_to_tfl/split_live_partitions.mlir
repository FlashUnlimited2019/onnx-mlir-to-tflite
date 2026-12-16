// SPDX-License-Identifier: Apache-2.0

// RUN: onnx-mlir-opt --allow-unregistered-dialect --convert-onnx-to-tfl --verify-each %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --allow-unregistered-dialect --convert-onnx-to-tfl=layout-mode=experimental --verify-each %s -split-input-file | FileCheck %s

// Multiple consumers, including a public output, share one slice.
module {
  func.func @shared(%x: tensor<2x6xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
    %sizes = arith.constant dense<3> : tensor<2xi64>
    %a, %b = "onnx.Split"(%x, %sizes) {axis = -1 : si64} : (tensor<2x6xf32>, tensor<2xi64>) -> (tensor<2x3xf32>, tensor<2x3xf32>)
    %n = "onnx.Neg"(%b) : (tensor<2x3xf32>) -> tensor<2x3xf32>
    return %n, %b : tensor<2x3xf32>, tensor<2x3xf32>
  }
  "onnx.EntryPoint"() {func = @shared} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-NOT: "tfl.split
// CHECK: %[[B:.*]] = arith.constant dense<[0, 3]> : tensor<2xi32>
// CHECK: %[[S:.*]] = arith.constant dense<[2, 3]> : tensor<2xi32>
// CHECK: %[[Y:.*]] = "tfl.slice"(%arg0, %[[B]], %[[S]])
// CHECK-NOT: "tfl.slice"
// CHECK: "tfl.neg"(%[[Y]])
// CHECK: return %{{.*}}, %[[Y]]

// -----

// Negative physical axis, an empty unused partition, and a gap between
// separately returned windows. Output order differs from partition order.
module {
  func.func @gaps(%x: tensor<2x9xf32>) -> (tensor<2x4xf32>, tensor<2x2xf32>) {
    %axis = arith.constant dense<-1> : tensor<i32>
    %sizes = arith.constant dense<[0, 2, 3, 4]> : tensor<4xi32>
    %a, %b, %c, %d = "tfl.split_v"(%x, %sizes, %axis) {num_splits = 4 : i32} : (tensor<2x9xf32>, tensor<4xi32>, tensor<i32>) -> (tensor<2x0xf32>, tensor<2x2xf32>, tensor<2x3xf32>, tensor<2x4xf32>)
    return %d, %b : tensor<2x4xf32>, tensor<2x2xf32>
  }
  "onnx.EntryPoint"() {func = @gaps} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-NOT: "tfl.split
// CHECK: %[[FIRST:.*]] = "tfl.slice"(%arg0,
// CHECK: %[[BEGIN:.*]] = arith.constant dense<[0, 5]> : tensor<2xi32>
// CHECK: %[[LAST:.*]] = "tfl.slice"(%arg0, %[[BEGIN]],
// CHECK-NOT: "tfl.slice"
// CHECK: return %[[LAST]], %[[FIRST]]

// -----

// A dead downstream split leaves only one live upstream partition.
module {
  func.func @cascade(%x: tensor<8xf32>) -> tensor<4xf32> {
    %axis = arith.constant dense<0> : tensor<i32>
    %a, %b = "tfl.split"(%axis, %x) {num_splits = 2 : i32} : (tensor<i32>, tensor<8xf32>) -> (tensor<4xf32>, tensor<4xf32>)
    %c, %d = "tfl.split"(%axis, %a) {num_splits = 2 : i32} : (tensor<i32>, tensor<4xf32>) -> (tensor<2xf32>, tensor<2xf32>)
    return %b : tensor<4xf32>
  }
  "onnx.EntryPoint"() {func = @cascade} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-NOT: "tfl.split
// CHECK: "tfl.slice"(%arg0,
// CHECK-NOT: "tfl.split
// CHECK: return

// -----

// Do not guess dynamic axes, silently repair inconsistent widths, create
// empty slices, or introduce non-portable Slice ranks.
module {
  func.func @guards(%x: tensor<6xf32>, %y: tensor<2x1x1x1x1x1xf32>, %dim: tensor<i32>) -> (tensor<3xf32>, tensor<2xf32>, tensor<0xf32>, tensor<1x1x1x1x1x1xf32>) {
    %axis = arith.constant dense<0> : tensor<i32>
    %a, %b = "tfl.split"(%dim, %x) {num_splits = 2 : i32} : (tensor<i32>, tensor<6xf32>) -> (tensor<3xf32>, tensor<3xf32>)
    %sizes = arith.constant dense<[2, 5]> : tensor<2xi32>
    %c, %d = "tfl.split_v"(%x, %sizes, %axis) {num_splits = 2 : i32} : (tensor<6xf32>, tensor<2xi32>, tensor<i32>) -> (tensor<2xf32>, tensor<5xf32>)
    %empty = arith.constant dense<[0, 6]> : tensor<2xi32>
    %e, %f = "tfl.split_v"(%x, %empty, %axis) {num_splits = 2 : i32} : (tensor<6xf32>, tensor<2xi32>, tensor<i32>) -> (tensor<0xf32>, tensor<6xf32>)
    %g, %h = "tfl.split"(%axis, %y) {num_splits = 2 : i32} : (tensor<i32>, tensor<2x1x1x1x1x1xf32>) -> (tensor<1x1x1x1x1x1xf32>, tensor<1x1x1x1x1x1xf32>)
    return %a, %c, %e, %g : tensor<3xf32>, tensor<2xf32>, tensor<0xf32>, tensor<1x1x1x1x1x1xf32>
  }
  "onnx.EntryPoint"() {func = @guards} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-COUNT-4: "tfl.split
// CHECK-NOT: "tfl.slice"
// CHECK: return

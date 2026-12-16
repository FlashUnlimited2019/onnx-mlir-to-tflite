// SPDX-License-Identifier: Apache-2.0

// RUN: onnx-mlir-opt --allow-unregistered-dialect --convert-onnx-to-tfl --verify-each %s -split-input-file | FileCheck %s
// RUN: onnx-mlir-opt --allow-unregistered-dialect --convert-onnx-to-tfl=layout-mode=experimental --verify-each %s -split-input-file | FileCheck %s

// Flatten two adjacent axes, then drop the singleton batch.
module {
  func.func @merge(%x: tensor<1x2x3x4xi32>) -> tensor<6x4xi32> {
    %p = arith.constant dense<[0, 3, 1, 2]> : tensor<4xi32>
    %s = arith.constant dense<[1, 4, 6]> : tensor<3xi32>
    %t = arith.constant dense<[4, 6]> : tensor<2xi32>
    %q = arith.constant dense<[1, 0]> : tensor<2xi32>
    %a = "tfl.transpose"(%x, %p) : (tensor<1x2x3x4xi32>, tensor<4xi32>) -> tensor<1x4x2x3xi32>
    %b = "tfl.reshape"(%a, %s) : (tensor<1x4x2x3xi32>, tensor<3xi32>) -> tensor<1x4x6xi32>
    %c = "tfl.reshape"(%b, %t) : (tensor<1x4x6xi32>, tensor<2xi32>) -> tensor<4x6xi32>
    %d = "tfl.transpose"(%c, %q) : (tensor<4x6xi32>, tensor<2xi32>) -> tensor<6x4xi32>
    return %d : tensor<6x4xi32>
  }
  "onnx.EntryPoint"() {func = @merge} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-NOT: "tfl.transpose"
// CHECK-NOT: "tfl.reshape"
// CHECK: %[[TARGET:.*]] = arith.constant dense<[6, 4]> : tensor<2xi32>
// CHECK: %[[R:.*]] = "tfl.reshape"(%arg0, %[[TARGET]])
// CHECK-NEXT: return %[[R]]

// -----

// Split a non-unit axis. The final permutation is not its own inverse.
module {
  func.func @split(%x: tensor<6x4xf32>) -> tensor<2x3x4xf32> {
    %p = arith.constant dense<[1, 0]> : tensor<2xi32>
    %s = arith.constant dense<[4, 2, 3]> : tensor<3xi32>
    %q = arith.constant dense<[1, 2, 0]> : tensor<3xi32>
    %a = "tfl.transpose"(%x, %p) : (tensor<6x4xf32>, tensor<2xi32>) -> tensor<4x6xf32>
    %b = "tfl.reshape"(%a, %s) : (tensor<4x6xf32>, tensor<3xi32>) -> tensor<4x2x3xf32>
    %c = "tfl.transpose"(%b, %q) : (tensor<4x2x3xf32>, tensor<3xi32>) -> tensor<2x3x4xf32>
    return %c : tensor<2x3x4xf32>
  }
  "onnx.EntryPoint"() {func = @split} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-NOT: "tfl.transpose"
// CHECK: %[[R:.*]] = "tfl.reshape"(%arg0, {{.*}} -> tensor<2x3x4xf32>
// CHECK-NEXT: return %[[R]]

// -----

// Equal extents conceal a swap of two real axes. A runtime shape must
// not be treated as a proven copy even if the declared shape matches.
module {
  func.func @guards(%x: tensor<2x2x4xf32>, %shape: tensor<2xi32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
    %p = arith.constant dense<[2, 1, 0]> : tensor<3xi32>
    %r = arith.constant dense<[2, 0, 1]> : tensor<3xi32>
    %s = arith.constant dense<4> : tensor<2xi32>
    %q = arith.constant dense<[1, 0]> : tensor<2xi32>
    %a = "tfl.transpose"(%x, %p) : (tensor<2x2x4xf32>, tensor<3xi32>) -> tensor<4x2x2xf32>
    %b = "tfl.reshape"(%a, %s) : (tensor<4x2x2xf32>, tensor<2xi32>) -> tensor<4x4xf32>
    %c = "tfl.transpose"(%b, %q) : (tensor<4x4xf32>, tensor<2xi32>) -> tensor<4x4xf32>
    %d = "tfl.transpose"(%x, %r) : (tensor<2x2x4xf32>, tensor<3xi32>) -> tensor<4x2x2xf32>
    %e = "tfl.reshape"(%d, %shape) : (tensor<4x2x2xf32>, tensor<2xi32>) -> tensor<4x4xf32>
    %f = "tfl.transpose"(%e, %q) : (tensor<4x4xf32>, tensor<2xi32>) -> tensor<4x4xf32>
    return %c, %f : tensor<4x4xf32>, tensor<4x4xf32>
  }
  "onnx.EntryPoint"() {func = @guards} : () -> ()
}
// CHECK-LABEL: func.func @main
// CHECK-COUNT-4: "tfl.transpose"
// CHECK: return

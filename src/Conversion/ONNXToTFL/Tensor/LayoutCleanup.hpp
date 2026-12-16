/*
 * SPDX-License-Identifier: Apache-2.0
 */

// Copyright 2026 FlashUnlimited2019.

#ifndef ONNX_MLIR_ONNX_TO_TFL_LAYOUT_CLEANUP_H
#define ONNX_MLIR_ONNX_TO_TFL_LAYOUT_CLEANUP_H

#include "mlir/Pass/Pass.h"

namespace onnx_mlir {

std::unique_ptr<mlir::Pass> createTFLSliceLivePartitionsPass();

} // namespace onnx_mlir

#endif

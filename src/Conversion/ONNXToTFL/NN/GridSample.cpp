/*
 * SPDX-License-Identifier: Apache-2.0
 */

// Copyright 2026 FlashUnlimited2019.

#include "src/Conversion/ONNXToTFL/ONNXToTFLCommon.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

using namespace mlir;

namespace onnx_mlir {
namespace {

// Only consider static shapes with positive dimensions (checked by the caller).
// Bound products before multiplying: TFL shapes and Gather offsets are i32.
bool fitsGridBudget(ArrayRef<int64_t> shape, int64_t limit) {
  for (int64_t dim : shape) {
    if (dim <= 0 || dim > limit)
      return false;
    limit /= dim;
  }
  return true;
}

float gridScale(int64_t extent, bool alignCorners) {
  return static_cast<float>(extent - (alignCorners ? 1 : 0)) * 0.5f;
}

// Follow only operations that preserve element values. A runtime grid with
// the right shape alone says nothing about its coordinate range.
bool hasNormalizedGrid(Value grid) {
  for (int i = 0; i < 8; ++i) {
    Operation *op = grid.getDefiningOp();
    if (!op)
      return false;
    if (isa<ONNXTanhOp, ONNXSigmoidOp>(op))
      return true;
    if (auto clip = dyn_cast<ONNXClipOp>(op)) {
      auto low = getConstantF32Values(clip.getMin());
      auto high = getConstantF32Values(clip.getMax());
      return succeeded(low) && succeeded(high) && low->size() == 1 &&
             high->size() == 1 && low->front() >= -1.0f &&
             low->front() <= high->front() && high->front() <= 1.0f;
    }
    if (!isa<ONNXIdentityOp, ONNXReshapeOp, ONNXTransposeOp, ONNXSqueezeOp,
            ONNXUnsqueezeOp>(op))
      return false;
    grid = op->getOperand(0);
  }
  return false;
}

struct AxisSamples {
  SmallVector<int32_t> lower, upper;
  SmallVector<float> fraction;

  bool append(float coordinate, int64_t extent, bool alignCorners) {
    // Keep the same FP32 rounding points as the runtime Add/Mul/Add chain.
    float shifted = coordinate + 1.0f;
    // Prevent contraction of the multiply with the half-pixel subtraction.
    volatile float scaled = shifted * gridScale(extent, alignCorners);
    float pixel = alignCorners ? scaled : scaled - 0.5f;
    if (!std::isfinite(pixel) || pixel < 0 || pixel > extent - 1)
      return false;
    int32_t base = static_cast<int32_t>(pixel);
    lower.push_back(base);
    // At the last pixel the upper neighbor has exactly zero weight.
    upper.push_back(base == extent - 1 ? base : base + 1);
    fraction.push_back(pixel - base);
    return true;
  }
};

// All intermediate shapes are physical. Gather along one axis with a vector
// of indices, or gather rows from a rank-two table with rank-three indices.
// Neither path builds a fifth dimension for interpolation neighbors.
class GridSampleBuilder {
public:
  GridSampleBuilder(ConversionPatternRewriter &rewriter, Location loc,
      Value input, RankedTensorType output, bool alignCorners)
      : rewriter(rewriter), loc(loc), input(input), output(output),
        alignCorners(alignCorners) {}

  Value interpolate(Value a, Value b, Value weight, RankedTensorType type) {
    Value delta = arithmetic("tfl.sub", type, b, a);
    return arithmetic(
        "tfl.add", type, a, arithmetic("tfl.mul", type, delta, weight));
  }

  Value separable(Value grid) {
    auto [n, h, w, c] = dimensions();
    int64_t oh = output.getDimSize(1), ow = output.getDimSize(2);
    // Limit constant inspection and the size of the horizontal pass. Use
    // the original ONNX constant, before the rank-four layout permutation.
    if (h > oh || !fitsGridBudget({n, oh, ow, 2}, 4 * 1024 * 1024) ||
        std::max(h, w) > (1 << 24))
      return {};
    auto data = getConstantF32Values(grid);
    if (failed(data) || static_cast<int64_t>(data->size()) != n * oh * ow * 2)
      return {};
    // Check every point and batch. Equal spacing is not required.
    for (int64_t i = 0; i < n * oh * ow; ++i) {
      if ((*data)[2 * i] != (*data)[2 * (i % ow)] ||
          (*data)[2 * i + 1] != (*data)[2 * ((i / ow) % oh) * ow + 1])
        return {};
    }
    AxisSamples x, y;
    for (int64_t i = 0; i < ow; ++i)
      if (!x.append((*data)[2 * i], w, alignCorners))
        return {};
    for (int64_t i = 0; i < oh; ++i)
      if (!y.append((*data)[2 * i * ow + 1], h, alignCorners))
        return {};

    auto along = [&](Value source, int32_t axis, const AxisSamples &samples,
                     RankedTensorType type) {
      int64_t length = type.getDimSize(axis);
      SmallVector<int64_t> weights(4, 1);
      weights[axis] = length;
      Value a = gather(source, ints({length}, samples.lower), axis, type);
      Value b = gather(source, ints({length}, samples.upper), axis, type);
      return interpolate(a, b, floats(weights, samples.fraction), type);
    };
    auto horizontal =
        RankedTensorType::get({n, h, ow, c}, rewriter.getF32Type());
    return along(along(input, 2, x, horizontal), 1, y, output);
  }

  // Use the same FP32 polynomial and accumulation order for both lookup
  // paths. The fast path evaluates both coordinate components together.
  SmallVector<Value> cubicWeights(Value fraction) {
    Type componentType = fraction.getType();
    auto f32Scalar = [&](float value) {
      return createF32ScalarTensorConstant(rewriter, loc, value);
    };
    auto cubicOne = [&](Value value) -> Value {
      Value square = arithmetic("tfl.mul", componentType, value, value);
      Value inner =
          arithmetic("tfl.mul", componentType, value, f32Scalar(1.25f));
      inner = arithmetic("tfl.sub", componentType, inner, f32Scalar(2.25f));
      return arithmetic("tfl.add", componentType,
          arithmetic("tfl.mul", componentType, inner, square), f32Scalar(1.0f));
    };
    auto cubicTwo = [&](Value value) -> Value {
      Value result =
          arithmetic("tfl.mul", componentType, value, f32Scalar(-0.75f));
      result = arithmetic("tfl.add", componentType, result, f32Scalar(3.75f));
      result = arithmetic("tfl.mul", componentType, result, value);
      result = arithmetic("tfl.add", componentType, result, f32Scalar(-6.0f));
      result = arithmetic("tfl.mul", componentType, result, value);
      return arithmetic("tfl.add", componentType, result, f32Scalar(3.0f));
    };

    SmallVector<Value> weights;
    weights.push_back(cubicTwo(
        arithmetic("tfl.add", componentType, fraction, f32Scalar(1.0f))));
    weights.push_back(cubicOne(fraction));
    Value oneMinus =
        arithmetic("tfl.sub", componentType, f32Scalar(1.0f), fraction);
    weights.push_back(cubicOne(oneMinus));
    weights.push_back(cubicTwo(
        arithmetic("tfl.sub", componentType, f32Scalar(2.0f), fraction)));
    return weights;
  }

  template <typename Lookup>
  Value interpolateCubic(
      ArrayRef<Value> xWeights, ArrayRef<Value> yWeights, Lookup lookup) {
    SmallVector<Value> rows;
    for (int32_t row = 0; row < 4; ++row) {
      Value rowValue;
      for (int32_t column = 0; column < 4; ++column) {
        Value sample = lookup(row - 1, column - 1);
        Value weighted =
            arithmetic("tfl.mul", output, sample, xWeights[column]);
        rowValue = column == 0
                       ? weighted
                       : arithmetic("tfl.add", output, rowValue, weighted);
      }
      rows.push_back(rowValue);
    }
    Value result;
    for (int32_t row = 0; row < 4; ++row) {
      Value weighted = arithmetic("tfl.mul", output, rows[row], yWeights[row]);
      result =
          row == 0 ? weighted : arithmetic("tfl.add", output, result, weighted);
    }

    return result;
  }

  Value lookup(Value grid, RankedTensorType logicalGridType, StringRef mode,
      StringRef padding, bool normalized) {
    auto [n, h, w, c] = dimensions();
    int64_t oh = output.getDimSize(1), ow = output.getDimSize(2);
    bool cubic = mode == "cubic", nearest = mode == "nearest";
    bool zeros = padding == "zeros";
    if (!normalized && (nearest || cubic || !zeros))
      return {};

    // Normalized coordinates reach [-0.5, size-0.5] with half-pixel
    // sampling, or [0, size-1] when aligned. Reserve the entire stencil
    // around floor(x): [0,1] for linear, [-1,2] for cubic. Unrestricted
    // linear sampling needs two zero cells on both sides even far outside.
    int32_t before = 2, after = 2;
    if (normalized) {
      if (cubic) {
        before = alignCorners ? 1 : 2;
      } else {
        before = zeros && !alignCorners ? 1 : 0;
        after = nearest ? before : 1;
      }
    }
    constexpr int64_t maxElements = 1 << 24;
    if (h > maxElements || w > maxElements)
      return {};
    int64_t ph = h + before + after, pw = w + before + after;
    // Bound the padded allocation to 64 MiB. Permit small (<=64 KiB)
    // copies for normalized grids; don't expand large maps for tiny crops.
    // Also bound the constant row and column maps for nonzero padding.
    if (!fitsGridBudget({n, ph, pw, c}, maxElements) ||
        (after && ph * pw > 2 * oh * ow &&
            (!normalized || n * ph * pw * c > 16384)) ||
        (!zeros && after && ph + pw > 65536))
      return {};

    Type f32 = rewriter.getF32Type(), i32 = rewriter.getI32Type();
    auto pair = RankedTensorType::get({n, oh, ow, 2}, f32);
    auto component = RankedTensorType::get({n, oh, ow, 1}, f32);
    auto indices = RankedTensorType::get({n, oh, ow}, i32);
    auto scalar = [&](float x) {
      return createF32ScalarTensorConstant(rewriter, loc, x);
    };
    auto integer = [&](int32_t x) {
      return createI32ScalarTensorConstant(rewriter, loc, x);
    };

    Value xy = emit("tfl.transpose", logicalGridType,
        {grid, createI32ShapeConstant(rewriter, loc, {0, 3, 1, 2})});
    xy = arithmetic("tfl.add", pair, xy, scalar(1));
    xy = arithmetic("tfl.mul", pair, xy,
        floats({2}, {gridScale(w, alignCorners), gridScale(h, alignCorners)}));
    if (!alignCorners)
      xy = arithmetic("tfl.add", pair, xy, scalar(-0.5f));
    auto limits = [&](int32_t adjust) {
      return floats({2},
          {static_cast<float>(w + adjust), static_cast<float>(h + adjust)});
    };
    // Within the normalized interval reflection never wraps. Nearest and
    // bilinear clamp the continuous coordinate; cubic pads each tap instead.
    if (!zeros && !cubic && !alignCorners) {
      xy = emit("tfl.maximum", pair, {xy, scalar(0)});
      xy = emit("tfl.minimum", pair, {xy, limits(-1)});
    }
    // Round before adding the halo origin: a shift by one changes tie parity.
    Value base = emit(nearest ? "tfl.round" : "tfl.floor", pair, {xy});
    auto split = [&](Value value) {
      return createTFLOperation(rewriter, loc, "tfl.split",
          TypeRange{component, component}, ValueRange{integer(3), value},
          {rewriter.getNamedAttr("num_splits", rewriter.getI32IntegerAttr(2))});
    };
    SmallVector<Value> xWeights, yWeights;
    if (!nearest) {
      Value fraction = arithmetic("tfl.sub", pair, xy, base);
      auto weights =
          cubic ? cubicWeights(fraction) : SmallVector<Value>{fraction};
      for (Value weight : weights) {
        Operation *parts = split(weight);
        xWeights.push_back(parts->getResult(0));
        yWeights.push_back(parts->getResult(1));
      }
    }

    // Keep the full stencil inside one batch, even for nonfinite inputs.
    // Sanitize addresses before casting; never clamp the weights.
    Value low = scalar((cubic ? 1 : 0) - before);
    Value valid = emit(
        "tfl.greater_equal", pair.clone(rewriter.getI1Type()), {base, low});
    Value bounded = emit("tfl.select_v2", pair, {valid, base, low});
    int32_t lastTap = nearest ? 0 : (cubic ? 2 : 1);
    bounded = emit("tfl.minimum", pair, {bounded, limits(after - lastTap - 1)});
    int32_t stride = pw;
    int32_t area = ph * pw;
    auto intPair = pair.clone(i32);
    Value offsets = arithmetic("tfl.mul", intPair,
        emit("tfl.cast", intPair, {bounded}), ints({2}, {1, stride}));
    Value linear = emit("tfl.sum", indices, {offsets, integer(3)},
        {rewriter.getNamedAttr("keep_dims", rewriter.getBoolAttr(false))});
    if (n > 1 || before) {
      SmallVector<int32_t> origins;
      for (int32_t i = 0; i < n; ++i)
        origins.push_back(i * area + before * (stride + 1));
      linear = arithmetic("tfl.add", indices, linear, ints({n, 1, 1}, origins));
    }

    Value padded = input;
    if (after && zeros) {
      padded = emit("tfl.pad", RankedTensorType::get({n, ph, pw, c}, f32),
          {input, ints({4, 2}, {0, 0, before, after, before, after, 0, 0})});
    } else if (after) {
      bool reflect = cubic && padding == "reflection";
      padded = extendAxis(input, 1, before, after, reflect);
      padded = extendAxis(padded, 2, before, after, reflect);
    }
    Value table = emit("tfl.reshape", RankedTensorType::get({n * area, c}, f32),
        {padded, createI32ShapeConstant(rewriter, loc, {n * area, c})});
    auto sample = [&](int32_t offset) {
      Value index =
          offset ? arithmetic("tfl.add", indices, linear, integer(offset))
                 : linear;
      return gather(table, index, 0, output);
    };
    if (nearest)
      return sample(0);
    if (cubic)
      return interpolateCubic(xWeights, yWeights,
          [&](int32_t row, int32_t col) { return sample(row * stride + col); });
    Value tl = sample(0), tr = sample(1);
    Value top = interpolate(tl, tr, xWeights.front(), output);
    Value bl = sample(stride), br = sample(stride + 1);
    Value bottom = interpolate(bl, br, xWeights.front(), output);
    return interpolate(top, bottom, yWeights.front(), output);
  }

private:
  // Precompute row/column maps for a small halo. Cubic reflection pads
  // discrete neighbors, not the continuous coordinate. With align_corners
  // the edge is excluded from the reflected segment, otherwise repeated.
  Value extendAxis(
      Value source, int32_t axis, int32_t before, int32_t after, bool reflect) {
    auto type = cast<RankedTensorType>(source.getType());
    SmallVector<int64_t> shape(type.getShape());
    int32_t size = shape[axis];
    shape[axis] += before + after;
    SmallVector<int32_t> map;
    map.reserve(shape[axis]);
    for (int32_t i = -before; i < size + after; ++i) {
      if (!reflect || size == 1) {
        map.push_back(std::clamp(i, 0, size - 1));
        continue;
      }
      int32_t period = 2 * (size - (alignCorners ? 1 : 0));
      int32_t j = (i % period + period) % period;
      map.push_back(j < size ? j : period - j - (alignCorners ? 0 : 1));
    }
    return gather(source, ints({shape[axis]}, map), axis,
        RankedTensorType::get(shape, type.getElementType()));
  }

  std::array<int64_t, 4> dimensions() const {
    auto shape = cast<RankedTensorType>(input.getType()).getShape();
    return {shape[0], shape[1], shape[2], shape[3]};
  }
  Value floats(ArrayRef<int64_t> shape, ArrayRef<float> values) {
    auto type = RankedTensorType::get(shape, rewriter.getF32Type());
    return arith::ConstantOp::create(
        rewriter, loc, type, DenseFPElementsAttr::get(type, values));
  }
  Value ints(ArrayRef<int64_t> shape, ArrayRef<int32_t> values) {
    auto type = RankedTensorType::get(shape, rewriter.getI32Type());
    return arith::ConstantOp::create(
        rewriter, loc, type, DenseIntElementsAttr::get(type, values));
  }
  Value emit(StringRef name, Type type, ValueRange operands,
      ArrayRef<NamedAttribute> attrs = {}) {
    return createTFLOperation(
        rewriter, loc, name, TypeRange{type}, operands, attrs)
        ->getResult(0);
  }
  Value arithmetic(StringRef name, Type type, Value lhs, Value rhs) {
    return emit(name, type, {lhs, rhs}, {getFusedActivationNone(rewriter)});
  }
  Value gather(Value source, Value indices, int32_t axis, Type type) {
    return emit("tfl.gather", type, {source, indices},
        {rewriter.getNamedAttr("axis", rewriter.getI32IntegerAttr(axis)),
            rewriter.getNamedAttr(
                "batch_dims", rewriter.getI32IntegerAttr(0))});
  }

  ConversionPatternRewriter &rewriter;
  Location loc;
  Value input;
  RankedTensorType output;
  bool alignCorners;
};

class GridSampleLowering final : public OpConversionPattern<ONNXGridSampleOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult matchAndRewrite(ONNXGridSampleOp op, OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    auto inputType = dyn_cast<RankedTensorType>(op.getX().getType());
    auto gridType = dyn_cast<RankedTensorType>(op.getGrid().getType());
    auto resultType = dyn_cast<RankedTensorType>(op.getY().getType());
    if (!inputType || !gridType || !resultType || inputType.getRank() != 4 ||
        gridType.getRank() != 4 || resultType.getRank() != 4 ||
        failed(validateStaticF32Tensor(op, inputType, "GridSample input")) ||
        failed(validateStaticF32Tensor(op, gridType, "GridSample grid")) ||
        failed(validateStaticF32Tensor(op, resultType, "GridSample result")))
      return op.emitError("ONNXToTFL GridSample requires static rank-4 FP32 "
                          "input, grid, and result tensors"),
             failure();

    StringRef mode = op.getMode();
    if (mode != "nearest" && mode != "linear" && mode != "bilinear" &&
        mode != "cubic")
      return op.emitError("ONNXToTFL GridSample supports nearest, bilinear, "
                          "and cubic mode"),
             failure();
    StringRef paddingMode = op.getPaddingMode();
    if (paddingMode != "zeros" && paddingMode != "border" &&
        paddingMode != "reflection")
      return op.emitError("ONNXToTFL GridSample supports zeros, border, and "
                          "reflection padding"),
             failure();
    if (op.getAlignCorners() != 0 && op.getAlignCorners() != 1)
      return op.emitError("GridSample align_corners must be 0 or 1"), failure();

    ArrayRef<int64_t> inputShape = inputType.getShape();
    ArrayRef<int64_t> gridShape = gridType.getShape();
    ArrayRef<int64_t> resultShape = resultType.getShape();
    int64_t batch = inputShape[0];
    int64_t channels = inputShape[1];
    int64_t inputHeight = inputShape[2];
    int64_t inputWidth = inputShape[3];
    int64_t outputHeight = gridShape[1];
    int64_t outputWidth = gridShape[2];
    if (batch <= 0 || channels <= 0 || inputHeight <= 0 || inputWidth <= 0 ||
        outputHeight <= 0 || outputWidth <= 0 || gridShape[0] != batch ||
        gridShape[3] != 2 || resultShape[0] != batch ||
        resultShape[1] != channels || resultShape[2] != outputHeight ||
        resultShape[3] != outputWidth)
      return op.emitError("GridSample static shapes are inconsistent"),
             failure();

    Location loc = op.getLoc();
    Type f32 = rewriter.getF32Type();
    Type i32 = rewriter.getI32Type();
    auto componentType =
        RankedTensorType::get({batch, outputHeight, outputWidth, 1}, f32);
    auto indexType =
        RankedTensorType::get({batch, outputHeight, outputWidth, 1}, i32);
    auto conditionType = RankedTensorType::get(
        {batch, outputHeight, outputWidth, 1}, rewriter.getI1Type());
    auto coordinateType =
        RankedTensorType::get({batch, outputHeight, outputWidth, 3}, i32);
    auto physicalResultType =
        cast<RankedTensorType>(convertRank4NCHWToNHWCType(resultType));
    GridSampleBuilder builder(rewriter, loc, adaptor.getX(), physicalResultType,
        op.getAlignCorners() != 0);
    constexpr int64_t i32Max = std::numeric_limits<int32_t>::max();
    if (fitsGridBudget(inputShape, i32Max) &&
        fitsGridBudget(gridShape, i32Max) &&
        fitsGridBudget(resultShape, i32Max) &&
        adaptor.getX().getType() == convertRank4NCHWToNHWCType(inputType) &&
        adaptor.getGrid().getType() == convertRank4NCHWToNHWCType(gridType)) {
      // Leave irregular constant grids on the existing constant-folding path.
      Value optimized;
      if (op.getGrid().getDefiningOp<ONNXConstantOp>()) {
        if ((mode == "linear" || mode == "bilinear") && paddingMode == "zeros")
          optimized = builder.separable(op.getGrid());
      } else if (!adaptor.getGrid().getDefiningOp<arith::ConstantOp>()) {
        optimized = builder.lookup(adaptor.getGrid(), gridType, mode,
            paddingMode, hasNormalizedGrid(op.getGrid()));
      }
      if (optimized) {
        rewriter.replaceOp(op, optimized);
        return success();
      }
    }
    SmallVector<NamedAttribute> fusedNone{getFusedActivationNone(rewriter)};

    auto binary = [&](StringRef name, Type type, Value lhs, Value rhs,
                      bool fused = true) -> Value {
      ArrayRef<NamedAttribute> attributes =
          fused ? fusedNone : ArrayRef<NamedAttribute>{};
      return createTFLOperation(rewriter, loc, name, TypeRange{type},
          ValueRange{lhs, rhs}, attributes)
          ->getResult(0);
    };
    auto f32Scalar = [&](float value) {
      return createF32ScalarTensorConstant(rewriter, loc, value);
    };
    auto i32Scalar = [&](int32_t value) {
      return createI32ScalarTensorConstant(rewriter, loc, value);
    };

    // Every rank-4 FP32 value enters this bridge in physical NHWC form. Grid
    // is logically NHW2 rather than NCHW, so undo that generic permutation
    // before interpreting its final coordinate dimension.
    Value gridPermutation = createI32ShapeConstant(rewriter, loc, {0, 3, 1, 2});
    Value logicalGrid = createTFLOperation(rewriter, loc, "tfl.transpose",
        TypeRange{gridType}, ValueRange{adaptor.getGrid(), gridPermutation})
                            ->getResult(0);
    auto sliceComponent = [&](int32_t component) -> Value {
      Value begin = createI32ShapeConstant(rewriter, loc, {0, 0, 0, component});
      Value size = createI32ShapeConstant(
          rewriter, loc, {batch, outputHeight, outputWidth, 1});
      return createTFLOperation(rewriter, loc, "tfl.slice",
          TypeRange{componentType}, ValueRange{logicalGrid, begin, size})
          ->getResult(0);
    };

    auto denormalize = [&](Value coordinate, int64_t extent) -> Value {
      Value shifted =
          binary("tfl.add", componentType, coordinate, f32Scalar(1.0f));
      float scale = gridScale(extent, op.getAlignCorners() != 0);
      Value scaled =
          binary("tfl.mul", componentType, shifted, f32Scalar(scale));
      if (op.getAlignCorners() != 0)
        return scaled;
      return binary("tfl.add", componentType, scaled, f32Scalar(-0.5f));
    };
    Value x = denormalize(sliceComponent(0), inputWidth);
    Value y = denormalize(sliceComponent(1), inputHeight);

    auto clampToPixels = [&](Value coordinate, int64_t extent) -> Value {
      Value clamped = binary("tfl.maximum", componentType, coordinate,
          f32Scalar(0.0f), /*fused=*/false);
      return binary("tfl.minimum", componentType, clamped,
          f32Scalar(static_cast<float>(extent - 1)), /*fused=*/false);
    };
    auto reflectCoordinate = [&](Value coordinate, int64_t extent) -> Value {
      if (extent == 1)
        return binary("tfl.mul", componentType, coordinate, f32Scalar(0.0f));
      float low = op.getAlignCorners() != 0 ? 0.0f : -0.5f;
      float high = op.getAlignCorners() != 0
                       ? static_cast<float>(extent - 1)
                       : static_cast<float>(extent) - 0.5f;
      float span = high - low;
      Value shifted =
          binary("tfl.sub", componentType, coordinate, f32Scalar(low));
      Value distance = createTFLOperation(rewriter, loc, "tfl.abs",
          TypeRange{componentType}, ValueRange{shifted})
                           ->getResult(0);
      Value quotient =
          binary("tfl.div", componentType, distance, f32Scalar(span));
      quotient = createTFLOperation(rewriter, loc, "tfl.floor",
          TypeRange{componentType}, ValueRange{quotient})
                     ->getResult(0);
      Value covered =
          binary("tfl.mul", componentType, quotient, f32Scalar(span));
      Value remainder = binary("tfl.sub", componentType, distance, covered);
      Value quotientI32 = createTFLOperation(
          rewriter, loc, "tfl.cast", TypeRange{indexType}, ValueRange{quotient})
                              ->getResult(0);
      Value parity = binary("tfl.floor_mod", indexType, quotientI32,
          i32Scalar(2), /*fused=*/false);
      Value even = createTFLOperation(rewriter, loc, "tfl.equal",
          TypeRange{conditionType}, ValueRange{parity, i32Scalar(0)})
                       ->getResult(0);
      Value fromLow =
          binary("tfl.add", componentType, remainder, f32Scalar(low));
      Value fromHigh =
          binary("tfl.sub", componentType, f32Scalar(high), remainder);
      return createTFLOperation(rewriter, loc, "tfl.select_v2",
          TypeRange{componentType}, ValueRange{even, fromLow, fromHigh})
          ->getResult(0);
    };
    if (mode != "cubic") {
      if (paddingMode == "border") {
        x = clampToPixels(x, inputWidth);
        y = clampToPixels(y, inputHeight);
      } else if (paddingMode == "reflection") {
        x = clampToPixels(reflectCoordinate(x, inputWidth), inputWidth);
        y = clampToPixels(reflectCoordinate(y, inputHeight), inputHeight);
      }
    }

    SmallVector<int32_t> batchValues;
    batchValues.reserve(batch);
    for (int32_t index = 0; index < batch; ++index)
      batchValues.push_back(index);
    auto batchVectorType = RankedTensorType::get({batch}, i32);
    Value batchVector =
        arith::ConstantOp::create(rewriter, loc, batchVectorType,
            DenseIntElementsAttr::get(batchVectorType, batchValues));
    auto batchSingletonType = RankedTensorType::get({batch, 1, 1, 1}, i32);
    Value batchSingletonShape =
        createI32ShapeConstant(rewriter, loc, {batch, 1, 1, 1});
    Value batchSingleton = createTFLOperation(rewriter, loc, "tfl.reshape",
        TypeRange{batchSingletonType},
        ValueRange{batchVector, batchSingletonShape})
                               ->getResult(0);
    Value batchBroadcastShape = createI32ShapeConstant(
        rewriter, loc, {batch, outputHeight, outputWidth, 1});
    Value batchCoordinates = createTFLOperation(rewriter, loc,
        "tfl.broadcast_to", TypeRange{indexType},
        ValueRange{batchSingleton, batchBroadcastShape})
                                 ->getResult(0);

    auto gather = [&](Value yIndex, Value xIndex,
                      bool discretePadding) -> Value {
      bool maskOutOfBounds = true;
      if (discretePadding && paddingMode == "border") {
        xIndex = binary("tfl.maximum", indexType, xIndex, i32Scalar(0),
            /*fused=*/false);
        xIndex = binary("tfl.minimum", indexType, xIndex,
            i32Scalar(inputWidth - 1), /*fused=*/false);
        yIndex = binary("tfl.maximum", indexType, yIndex, i32Scalar(0),
            /*fused=*/false);
        yIndex = binary("tfl.minimum", indexType, yIndex,
            i32Scalar(inputHeight - 1), /*fused=*/false);
        maskOutOfBounds = false;
      } else if (discretePadding && paddingMode == "reflection") {
        Value xFloat = createTFLOperation(rewriter, loc, "tfl.cast",
            TypeRange{componentType}, ValueRange{xIndex})
                           ->getResult(0);
        Value yFloat = createTFLOperation(rewriter, loc, "tfl.cast",
            TypeRange{componentType}, ValueRange{yIndex})
                           ->getResult(0);
        xIndex =
            createTFLOperation(rewriter, loc, "tfl.cast", TypeRange{indexType},
                ValueRange{clampToPixels(
                    reflectCoordinate(xFloat, inputWidth), inputWidth)})
                ->getResult(0);
        yIndex =
            createTFLOperation(rewriter, loc, "tfl.cast", TypeRange{indexType},
                ValueRange{clampToPixels(
                    reflectCoordinate(yFloat, inputHeight), inputHeight)})
                ->getResult(0);
        maskOutOfBounds = false;
      }
      Value zero = i32Scalar(0);
      Value xInLower = createTFLOperation(rewriter, loc, "tfl.greater_equal",
          TypeRange{conditionType}, ValueRange{xIndex, zero})
                           ->getResult(0);
      Value xInUpper = createTFLOperation(rewriter, loc, "tfl.less",
          TypeRange{conditionType}, ValueRange{xIndex, i32Scalar(inputWidth)})
                           ->getResult(0);
      Value yInLower = createTFLOperation(rewriter, loc, "tfl.greater_equal",
          TypeRange{conditionType}, ValueRange{yIndex, zero})
                           ->getResult(0);
      Value yInUpper = createTFLOperation(rewriter, loc, "tfl.less",
          TypeRange{conditionType}, ValueRange{yIndex, i32Scalar(inputHeight)})
                           ->getResult(0);
      Value xInBounds = createTFLOperation(rewriter, loc, "tfl.logical_and",
          TypeRange{conditionType}, ValueRange{xInLower, xInUpper})
                            ->getResult(0);
      Value yInBounds = createTFLOperation(rewriter, loc, "tfl.logical_and",
          TypeRange{conditionType}, ValueRange{yInLower, yInUpper})
                            ->getResult(0);
      Value inBounds = createTFLOperation(rewriter, loc, "tfl.logical_and",
          TypeRange{conditionType}, ValueRange{xInBounds, yInBounds})
                           ->getResult(0);

      Value safeX =
          binary("tfl.maximum", indexType, xIndex, zero, /*fused=*/false);
      safeX = binary("tfl.minimum", indexType, safeX, i32Scalar(inputWidth - 1),
          /*fused=*/false);
      Value safeY =
          binary("tfl.maximum", indexType, yIndex, zero, /*fused=*/false);
      safeY = binary("tfl.minimum", indexType, safeY,
          i32Scalar(inputHeight - 1), /*fused=*/false);
      SmallVector<NamedAttribute> concatAttributes{
          rewriter.getNamedAttr("axis", rewriter.getI32IntegerAttr(3)),
          getFusedActivationNone(rewriter)};
      Value coordinates = createTFLOperation(rewriter, loc, "tfl.concatenation",
          TypeRange{coordinateType}, ValueRange{batchCoordinates, safeY, safeX},
          concatAttributes)
                              ->getResult(0);
      Value sampled = createTFLOperation(rewriter, loc, "tfl.gather_nd",
          TypeRange{physicalResultType},
          ValueRange{adaptor.getX(), coordinates})
                          ->getResult(0);
      if (!maskOutOfBounds)
        return sampled;
      Value mask = createTFLOperation(rewriter, loc, "tfl.cast",
          TypeRange{componentType}, ValueRange{inBounds})
                       ->getResult(0);
      return binary("tfl.mul", physicalResultType, sampled, mask);
    };

    auto toI32 = [&](Value value) -> Value {
      return createTFLOperation(
          rewriter, loc, "tfl.cast", TypeRange{indexType}, ValueRange{value})
          ->getResult(0);
    };
    if (mode == "cubic") {
      Value xFloor = createTFLOperation(
          rewriter, loc, "tfl.floor", TypeRange{componentType}, ValueRange{x})
                         ->getResult(0);
      Value yFloor = createTFLOperation(
          rewriter, loc, "tfl.floor", TypeRange{componentType}, ValueRange{y})
                         ->getResult(0);
      Value xFraction = binary("tfl.sub", componentType, x, xFloor);
      Value yFraction = binary("tfl.sub", componentType, y, yFloor);

      auto xWeights = builder.cubicWeights(xFraction);
      auto yWeights = builder.cubicWeights(yFraction);
      auto neighbors = [&](Value base) {
        std::array<Value, 4> indices;
        for (int32_t i = 0; i < 4; ++i)
          indices[i] =
              i == 1 ? base
                     : binary("tfl.add", indexType, base, i32Scalar(i - 1));
        return indices;
      };
      auto xs = neighbors(toI32(xFloor));
      auto ys = neighbors(toI32(yFloor));
      Value result = builder.interpolateCubic(
          xWeights, yWeights, [&](int32_t row, int32_t column) {
            return gather(ys[row + 1], xs[column + 1],
                /*discretePadding=*/true);
          });
      rewriter.replaceOp(op, result);
      return success();
    }
    if (mode == "nearest") {
      Value roundedX = createTFLOperation(
          rewriter, loc, "tfl.round", TypeRange{componentType}, ValueRange{x})
                           ->getResult(0);
      Value roundedY = createTFLOperation(
          rewriter, loc, "tfl.round", TypeRange{componentType}, ValueRange{y})
                           ->getResult(0);
      rewriter.replaceOp(op, gather(toI32(roundedY), toI32(roundedX), false));
      return success();
    }

    Value xFloor = createTFLOperation(
        rewriter, loc, "tfl.floor", TypeRange{componentType}, ValueRange{x})
                       ->getResult(0);
    Value yFloor = createTFLOperation(
        rewriter, loc, "tfl.floor", TypeRange{componentType}, ValueRange{y})
                       ->getResult(0);
    Value x0 = toI32(xFloor);
    Value y0 = toI32(yFloor);
    Value x1 = binary("tfl.add", indexType, x0, i32Scalar(1));
    Value y1 = binary("tfl.add", indexType, y0, i32Scalar(1));
    Value xWeight = binary("tfl.sub", componentType, x, xFloor);
    Value yWeight = binary("tfl.sub", componentType, y, yFloor);

    Value topLeft = gather(y0, x0, false);
    Value topRight = gather(y0, x1, false);
    Value bottomLeft = gather(y1, x0, false);
    Value bottomRight = gather(y1, x1, false);
    Value top =
        builder.interpolate(topLeft, topRight, xWeight, physicalResultType);
    Value bottom = builder.interpolate(
        bottomLeft, bottomRight, xWeight, physicalResultType);
    Value result =
        builder.interpolate(top, bottom, yWeight, physicalResultType);
    rewriter.replaceOp(op, result);
    return success();
  }
};

} // namespace

void populateLoweringONNXGridSampleOpToTFLPatterns(
    RewritePatternSet &patterns, TypeConverter &typeConverter) {
  patterns.add<GridSampleLowering>(typeConverter, patterns.getContext());
}

} // namespace onnx_mlir

/*
 * SPDX-License-Identifier: Apache-2.0
 */

// Copyright 2026 FlashUnlimited2019.

#include "src/Conversion/ONNXToTFL/ONNXToTFLCommon.hpp"

#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringSwitch.h"

#include <limits>

using namespace mlir;

namespace onnx_mlir {
namespace {

constexpr int64_t limit = std::numeric_limits<int32_t>::max();

// Only work with concrete physical tensors that fit the runtime's indexing.
RankedTensorType tensor(Value v) {
  auto t = dyn_cast<RankedTensorType>(v.getType());
  if (!t || t.getEncoding() || t.getRank() > 4)
    return {};
  int64_t count = 1;
  for (int64_t d : t.getShape()) {
    if (d <= 0 || count > limit / d)
      return {};
    count *= d;
  }
  return t;
}

bool fp(Value v, ArrayRef<int64_t> dims) {
  auto t = tensor(v);
  return t && t.getElementType().isF32() && t.getShape() == dims;
}

bool is(Operation *op, StringRef name, unsigned inputs) {
  return op && op->getName().getStringRef() == name &&
         op->getNumOperands() == inputs && op->getNumResults() == 1 &&
         !op->getNumRegions() && !op->getNumSuccessors();
}

bool attr(Operation *op, StringRef key, int32_t expected) {
  auto a = op->getAttrOfType<IntegerAttr>(key);
  return a && a.getType().isInteger(32) && a.getInt() == expected;
}

bool plain(Operation *op) {
  auto a = op->getAttrOfType<StringAttr>("fused_activation_function");
  return a && a.getValue() == "NONE";
}

bool ints(Value v, ArrayRef<int64_t> expected) {
  auto t = tensor(v);
  if (!t || !t.getElementType().isSignlessInteger(32) ||
      t.getNumElements() != static_cast<int64_t>(expected.size()))
    return false;
  auto data = getConstantIntValues(v);
  return succeeded(data) && llvm::equal(*data, expected);
}

bool reshapeOp(Operation *op) {
  if (!is(op, "tfl.reshape", 2))
    return false;
  auto x = tensor(op->getOperand(0)), y = tensor(op->getResult(0));
  return x && y && x.getElementType() == y.getElementType() &&
         x.getNumElements() == y.getNumElements() &&
         ints(op->getOperand(1), y.getShape());
}

// A static NHWC image flattened in channel-first order. Check permutations
// even when the extents happen to be identical.
Value imageSource(Value flat) {
  auto reshape = flat.getDefiningOp();
  if (!reshapeOp(reshape))
    return {};
  auto tr = reshape->getOperand(0).getDefiningOp();
  if (!is(tr, "tfl.transpose", 2) || !tr->hasOneUse() ||
      !ints(tr->getOperand(1), {0, 3, 1, 2}))
    return {};
  Value src = tr->getOperand(0);
  auto t = tensor(src);
  if (!t || t.getRank() != 4 || t.getDimSize(0) != 1 ||
      !t.getElementType().isF32() ||
      !fp(tr->getResult(0),
          {1, t.getDimSize(3), t.getDimSize(1), t.getDimSize(2)}))
    return {};
  return src;
}

// Recognize the inverse boundary: [1,C,H,W] -> [1,H,W,C].
Value imageResult(Operation *tr) {
  if (!is(tr, "tfl.transpose", 2) || !ints(tr->getOperand(1), {0, 2, 3, 1}))
    return {};
  auto t = tensor(tr->getResult(0));
  auto reshape = tr->getOperand(0).getDefiningOp();
  if (!t || !t.getElementType().isF32() || t.getRank() != 4 ||
      t.getDimSize(0) != 1 || !reshapeOp(reshape) || !reshape->hasOneUse() ||
      !fp(tr->getOperand(0),
          {1, t.getDimSize(3), t.getDimSize(1), t.getDimSize(2)}))
    return {};
  return reshape->getOperand(0);
}

// Represent a weighted sum in postfix order. An empty pair denotes an Add.
// Comparing the full sequence also checks association and operand order.
struct Samples {
  SmallVector<std::pair<Value, Value>> terms;
  Value table;
  int64_t taps = 0;

  bool match(Value v, int64_t c, int64_t n, unsigned depth = 0) {
    auto op = v.getDefiningOp();
    if (depth > 16 || terms.size() >= 64 || !v.hasOneUse() ||
        !fp(v, {1, c, n}) || !op || !plain(op))
      return false;
    if (is(op, "tfl.add", 2)) {
      if (!match(op->getOperand(0), c, n, depth + 1) ||
          !match(op->getOperand(1), c, n, depth + 1))
        return false;
      terms.emplace_back();
      return true;
    }
    if (!is(op, "tfl.mul", 2))
      return false;
    Value weight = op->getOperand(1);
    auto gather = op->getOperand(0).getDefiningOp();
    if (!is(gather, "tfl.gather", 2) || !gather->hasOneUse() ||
        !attr(gather, "axis", 2) || !attr(gather, "batch_dims", 0) ||
        !fp(op->getOperand(0), {1, c, n}) || !fp(weight, {1, 1, n}) ||
        !reshapeOp(weight.getDefiningOp()))
      return false;
    Value idx = gather->getOperand(1);
    auto t = tensor(idx);
    if (!t || t.getRank() != 1 || t.getDimSize(0) != n ||
        (!t.getElementType().isSignlessInteger(32) &&
            !t.getElementType().isSignlessInteger(64)) ||
        (table && table != gather->getOperand(0)))
      return false;
    table = gather->getOperand(0);
    terms.emplace_back(idx, weight);
    ++taps;
    return true;
  }

  Value source(int64_t c) const {
    Value src = imageSource(table);
    if (!src || tensor(src).getDimSize(3) != c ||
        !fp(table, {1, c, tensor(src).getNumElements() / c}))
      return {};
    return src;
  }
};

Value constant(PatternRewriter &r, Location loc, ArrayRef<int64_t> dims) {
  SmallVector<int32_t> v(dims.begin(), dims.end());
  auto t =
      RankedTensorType::get({static_cast<int64_t>(v.size())}, r.getI32Type());
  return arith::ConstantOp::create(r, loc, t, DenseIntElementsAttr::get(t, v));
}

// Reorient a closed pointwise component [1,N] -> [N,1] between reshapes.
// Every non-scalar operand must participate and every exit must be a data
// reshape. Otherwise leave the component alone and reshape just the weight.
void orientWeight(PatternRewriter &r, Value start, int64_t n) {
  if (n <= 1 || !fp(start, {1, n}))
    return;
  llvm::SetVector<Value> queue;
  queue.insert(start);
  unsigned budget = 512;
  for (unsigned i = 0; i < queue.size(); ++i) {
    Value v = queue[i];
    auto op = v.getDefiningOp();
    auto t = tensor(v);
    if (!op || !t || t.getRank() != 2 || t.getDimSize(0) != 1 ||
        t.getDimSize(1) != n || op->getNumResults() != 1 ||
        op->getNumRegions() || op->getNumSuccessors())
      return;
    if (!reshapeOp(op)) {
      unsigned arity =
          llvm::StringSwitch<unsigned>(op->getName().getStringRef())
              .Cases({"tfl.cast", "tfl.floor"}, 1)
              .Cases({"tfl.add", "tfl.sub", "tfl.mul", "tfl.minimum",
                         "tfl.maximum"},
                  2)
              .Default(0);
      if (!arity || op->getNumOperands() != arity)
        return;
      for (Value input : op->getOperands()) {
        auto type = tensor(input);
        if (!type || type.getRank() > 2)
          return;
        if (type.getNumElements() != 1)
          queue.insert(input);
      }
    }
    for (auto &use : v.getUses()) {
      Operation *user = use.getOwner();
      if (!budget-- || user->getNumResults() != 1)
        return;
      if (reshapeOp(user)) {
        if (use.getOperandNumber() != 0)
          return;
      } else {
        queue.insert(user->getResult(0));
      }
    }
  }
  OpBuilder::InsertionGuard guard(r);
  for (Value v : queue) {
    auto op = v.getDefiningOp();
    auto type = RankedTensorType::get({n, 1}, tensor(v).getElementType());
    Value shape;
    if (is(op, "tfl.reshape", 2)) {
      r.setInsertionPoint(op);
      shape = constant(r, op->getLoc(), {n, 1});
    }
    r.modifyOpInPlace(op, [&] {
      if (shape)
        op->setOperand(1, shape);
      v.setType(type);
    });
  }
}

// Prune only matched, now unused pure operations. Never visit indices,
// padding values, or the original feature producers.
void pruneSum(PatternRewriter &r, Value v) {
  auto op = v.getDefiningOp();
  Value a = op->getOperand(0), b = op->getOperand(1);
  bool add = is(op, "tfl.add", 2);
  r.eraseOp(op);
  if (add) {
    pruneSum(r, a);
    pruneSum(r, b);
  } else {
    r.eraseOp(a.getDefiningOp());
    if (b.use_empty())
      r.eraseOp(b.getDefiningOp());
  }
}

void erasePair(PatternRewriter &r, Value result) {
  Operation *op = result.getDefiningOp();
  auto prev = op->getOperand(0).getDefiningOp();
  r.eraseOp(op);
  r.eraseOp(prev);
}

struct Emit {
  PatternRewriter &r;
  Location loc;

  Value make(StringRef name, ArrayRef<int64_t> dims, ValueRange args,
      ArrayRef<NamedAttribute> attrs = {}) {
    OperationState state(loc, name);
    state.addOperands(args);
    state.addTypes(RankedTensorType::get(dims, r.getF32Type()));
    state.addAttributes(attrs);
    return r.create(state)->getResult(0);
  }
  Value reshape(Value v, ArrayRef<int64_t> dims) {
    if (fp(v, dims))
      return v;
    return make("tfl.reshape", dims, {v, constant(r, loc, dims)});
  }
  Value binary(StringRef name, Value a, Value b, ArrayRef<int64_t> dims) {
    return make(name, dims, {a, b},
        {r.getNamedAttr("fused_activation_function", r.getStringAttr("NONE"))});
  }
  Value sample(const Samples &s, Value matrix, int64_t n, int64_t c) {
    SmallVector<Value> stack;
    for (auto [idx, weight] : s.terms) {
      if (!idx) {
        Value b = stack.pop_back_val(), a = stack.pop_back_val();
        stack.push_back(binary("tfl.add", a, b, {n, c}));
        continue;
      }
      Value w = weight.getDefiningOp()->getOperand(0);
      orientWeight(r, w, n);
      Value g = make("tfl.gather", {n, c}, {matrix, idx},
          {r.getNamedAttr("axis", r.getI32IntegerAttr(0)),
              r.getNamedAttr("batch_dims", r.getI32IntegerAttr(0))});
      stack.push_back(binary("tfl.mul", g, reshape(w, {n, 1}), {n, c}));
    }
    return stack.front();
  }
};

// Rewrite all sampling trees reading the same table together so that no
// transposed copy or duplicate channel-last matrix needs to survive.
struct RowGather final : RewritePattern {
  explicit RowGather(MLIRContext *ctx)
      : RewritePattern("tfl.reshape", 1, ctx) {}
  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &r) const override {
    if (!reshapeOp(op))
      return failure();
    Value table = op->getResult(0);
    auto type = tensor(table);
    if (type.getRank() != 3 || type.getDimSize(0) != 1 ||
        type.getDimSize(1) < 2 || table.use_empty())
      return failure();
    Value src = imageSource(table);
    int64_t c = type.getDimSize(1), rows = type.getDimSize(2);
    if (!src || tensor(src).getDimSize(3) != c)
      return failure();
    llvm::SetVector<Operation *> ends;
    unsigned count = 0;
    for (Operation *user : table.getUsers()) {
      if (++count > 128 || !is(user, "tfl.gather", 2) ||
          user->getOperand(0) != table)
        return failure();
      Operation *cur = user;
      for (unsigned i = 0; i < 20 && cur->hasOneUse(); ++i) {
        cur = *cur->getUsers().begin();
        if (!is(cur, "tfl.mul", 2) && !is(cur, "tfl.add", 2))
          break;
      }
      if (!reshapeOp(cur) || !cur->hasOneUse())
        return failure();
      ends.insert(*cur->getUsers().begin());
    }
    SmallVector<Samples, 2> plans(ends.size());
    unsigned matched = 0;
    for (auto [i, end] : llvm::enumerate(ends)) {
      auto sum = imageResult(end);
      if (!sum || tensor(end->getResult(0)).getDimSize(3) != c ||
          !plans[i].match(
              sum, c, tensor(end->getResult(0)).getNumElements() / c) ||
          plans[i].table != table)
        return failure();
      // Each replacement weight view must retire at least one old view.
      // A shared view is handled separately by the packed-group rewrite.
      for (const auto &term : plans[i].terms)
        if (term.second && !term.second.hasOneUse())
          return failure();
      matched += plans[i].taps;
    }
    if (matched != count)
      return failure();
    Emit emit{r, op->getLoc()};
    Value matrix = emit.reshape(src, {rows, c});
    for (auto [i, end] : llvm::enumerate(ends)) {
      r.setInsertionPoint(end);
      auto t = tensor(end->getResult(0));
      auto sum = imageResult(end);
      auto view = end->getOperand(0).getDefiningOp();
      Value out = emit.sample(plans[i], matrix, t.getNumElements() / c, c);
      r.replaceOp(end, emit.reshape(out, t.getShape()));
      r.eraseOp(view);
      pruneSum(r, sum);
    }
    erasePair(r, table);
    return success();
  }
};

// A packed group must consume the corresponding channel slice exclusively.
// This excludes reordered, skipped or externally observable groups.
Operation *splitOf(Value piece, unsigned group, unsigned groups, int64_t h,
    int64_t w, int64_t c) {
  auto op = piece.getDefiningOp();
  if (!op || op->getName().getStringRef() != "tfl.split" ||
      op->getNumResults() != groups || op->getNumOperands() != 2 ||
      op->getNumRegions() || op->getNumSuccessors() ||
      op->getResult(group) != piece || !piece.hasOneUse() ||
      !attr(op, "num_splits", groups) || !ints(op->getOperand(0), {3}) ||
      !fp(piece, {1, h, w, c}) || !fp(op->getOperand(1), {1, h, w, c * groups}))
    return nullptr;
  return op;
}

struct Group {
  Samples samples;
  Operation *left = nullptr, *right = nullptr, *pad = nullptr;
  Value mean, product, ref, view;
  int64_t c = 0;
  bool match(Value result, unsigned i, unsigned groups, int64_t d, int64_t h,
      int64_t w) {
    if (!result.hasOneUse() || !fp(result, {1, h, w, d}))
      return false;
    mean = imageResult(result.getDefiningOp());
    if (!mean || !mean.hasOneUse() || !fp(mean, {d, h, w}))
      return false;
    auto reduce = mean.getDefiningOp();
    if (!is(reduce, "tfl.mean", 2) || !ints(reduce->getOperand(1), {0}) ||
        reduce->getAttr("keep_dims") !=
            BoolAttr::get(reduce->getContext(), false))
      return false;
    product = reduce->getOperand(0);
    auto t = tensor(product);
    auto mul = product.getDefiningOp();
    if (!is(mul, "tfl.mul", 2) || !plain(mul) || !product.hasOneUse() || !t ||
        t.getRank() != 4 || t.getNumElements() > limit / groups)
      return false;
    c = t.getDimSize(0);
    ref = mul->getOperand(0);
    view = mul->getOperand(1);
    if (c < 2 || !fp(product, {c, d, h, w}) || !fp(ref, {c, 1, h, w}) ||
        !fp(view, {c, d, h, w}) || !ref.hasOneUse() || !view.hasOneUse() ||
        !reshapeOp(view.getDefiningOp()))
      return false;
    Value lhs = imageSource(ref);
    if (!lhs)
      return false;
    left = splitOf(lhs, i, groups, h, w, c);
    if (!left ||
        !samples.match(view.getDefiningOp()->getOperand(0), c, d * h * w) ||
        !samples.table.hasNUses(samples.taps))
      return false;
    Value image = samples.source(c);
    if (!image || !image.hasOneUse() ||
        tensor(image).getNumElements() > limit / groups)
      return false;
    pad = image.getDefiningOp();
    if (!is(pad, "tfl.padv2", 3) && !is(pad, "tfl.pad", 2))
      return false;
    auto p = tensor(pad->getOperand(1));
    if (!p || !p.getElementType().isSignlessInteger(32) || p.getRank() != 2 ||
        p.getDimSize(0) != 4 || p.getDimSize(1) != 2 ||
        (pad->getNumOperands() == 3 && !fp(pad->getOperand(2), {})))
      return false;
    auto pads = getConstantIntValues(pad->getOperand(1));
    if (failed(pads) || pads->size() != 8 || (*pads)[0] || (*pads)[1] ||
        (*pads)[6] || (*pads)[7] ||
        llvm::any_of(*pads, [](int64_t v) { return v < 0; }) ||
        !fp(image,
            {1, h + (*pads)[2] + (*pads)[3], w + (*pads)[4] + (*pads)[5], c}))
      return false;
    right = splitOf(pad->getOperand(0), i, groups, h, w, c);
    return right && right != left;
  }
  bool equivalent(const Group &other) const {
    if (left != other.left || right != other.right || c != other.c ||
        samples.terms != other.samples.terms ||
        pad->getName() != other.pad->getName() ||
        pad->getResult(0).getType() != other.pad->getResult(0).getType())
      return false;
    for (unsigned i = 1; i < pad->getNumOperands(); ++i) {
      Value a = pad->getOperand(i), b = other.pad->getOperand(i);
      if (a == b)
        continue;
      auto ca = a.getDefiningOp<arith::ConstantOp>();
      auto cb = b.getDefiningOp<arith::ConstantOp>();
      if (!ca || !cb || ca.getValue() != cb.getValue())
        return false;
    }
    return true;
  }
};

// Pack equal channel splits only when the entire grouped correlation closes
// at the concat. [D,H*W,G,C] keeps each group's reduction independent and
// avoids ever expanding the intermediate to [D,H,W,G,C].
struct PackGroups final : RewritePattern {
  explicit PackGroups(MLIRContext *ctx)
      : RewritePattern("tfl.concatenation", 2, ctx) {}
  LogicalResult matchAndRewrite(
      Operation *op, PatternRewriter &r) const override {
    unsigned groups = op->getNumOperands();
    if (groups < 2 || groups > 64 || !is(op, "tfl.concatenation", groups) ||
        !attr(op, "axis", 3) || !plain(op))
      return failure();
    auto t = tensor(op->getResult(0));
    if (!t || t.getRank() != 4 || !t.getElementType().isF32() ||
        t.getDimSize(0) != 1 || t.getDimSize(3) % groups)
      return failure();
    int64_t h = t.getDimSize(1), w = t.getDimSize(2),
            d = t.getDimSize(3) / groups;
    SmallVector<Group, 2> plans(groups);
    auto &first = plans.front();
    for (unsigned i = 0; i < groups; ++i)
      if (!plans[i].match(op->getOperand(i), i, groups, d, h, w) ||
          (i && !plans[i].equivalent(first)))
        return failure();

    Emit emit{r, op->getLoc()};
    int64_t c = first.c, width = groups * c;
    auto pad = first.pad;
    auto shape = tensor(pad->getResult(0));
    SmallVector<Value> inputs(pad->getOperands());
    inputs[0] = first.right->getOperand(1);
    Value padded = emit.make(pad->getName().getStringRef(),
        {1, shape.getDimSize(1), shape.getDimSize(2), width}, inputs,
        pad->getAttrs());
    Value matrix = emit.reshape(padded, {shape.getNumElements() / c, width});
    Value sum = emit.sample(first.samples, matrix, d * h * w, width);
    Value rhs = emit.reshape(sum, {d, h * w, groups, c});
    Value lhs = emit.reshape(first.left->getOperand(1), {1, h * w, groups, c});
    Value product = emit.binary("tfl.mul", lhs, rhs, {d, h * w, groups, c});
    Value mean = emit.make("tfl.mean", {d, h * w, groups},
        {product, constant(r, emit.loc, {3})},
        {r.getNamedAttr("keep_dims", r.getBoolAttr(false))});
    Value ordered = emit.make("tfl.transpose", {h * w, groups, d},
        {mean, constant(r, emit.loc, {1, 2, 0})});
    SmallVector<Value> old(op->getOperands());
    r.replaceOp(op, emit.reshape(ordered, t.getShape()));
    for (auto [v, plan] : llvm::zip(old, plans)) {
      erasePair(r, v);
      r.eraseOp(plan.mean.getDefiningOp());
      r.eraseOp(plan.product.getDefiningOp());
      erasePair(r, plan.ref);
      Value root = plan.view.getDefiningOp()->getOperand(0);
      r.eraseOp(plan.view.getDefiningOp());
      pruneSum(r, root);
      erasePair(r, plan.samples.table);
      r.eraseOp(plan.pad);
    }
    r.eraseOp(first.left);
    r.eraseOp(first.right);
    return success();
  }
};

} // namespace

LogicalResult optimizeTFLSampling(ModuleOp module) {
  SmallVector<Operation *> roots;
  module.walk([&](Operation *op) {
    auto name = op->getName().getStringRef();
    if (name == "tfl.reshape" || name == "tfl.concatenation")
      roots.push_back(op);
  });
  RewritePatternSet patterns(module.getContext());
  patterns.add<RowGather, PackGroups>(module.getContext());
  GreedyRewriteConfig config;
  config.setStrictness(GreedyRewriteStrictness::ExistingOps)
      .setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled)
      .enableFolding(false)
      .enableConstantCSE(false);
  return applyOpPatternsGreedily(
      roots, FrozenRewritePatternSet(std::move(patterns)), config);
}

} // namespace onnx_mlir

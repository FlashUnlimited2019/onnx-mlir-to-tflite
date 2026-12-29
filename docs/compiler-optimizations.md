<!-- SPDX-License-Identifier: Apache-2.0 -->

# Compiler Optimizations

The compiler uses static shapes, constant values, and ONNX axis semantics to
remove tensor copies, reduce computation ranks, and select TFLite builtins.
Some rewrites target backend compatibility rather than operator count. For
example, replacing a partially used split with two slices adds an operator
but removes outputs that some backends cannot handle.

## Optimization overview

| Area | What can change |
| --- | --- |
| [Graph simplification](#graph-simplification) | Replace static sequences with tensor operations and avoid high-rank intermediates. |
| [Layout optimization](#layout-optimization) | Propagate layouts and eliminate redundant transposes around views, slices, and tiles. |
| [Transformers and matrix operations](#transformers-and-matrix-operations) | Pack projections, fold matrix transposes, and reduce batch rank. |
| [Convolution](#convolution-rank-reduction) | Lower eligible Conv3D forms to Conv2D and fold channel shuffles into weights. |
| [Indexing and updates](#indexing-and-tensor-updates) | Replace regular gathers and scatters with slices, fold indices, and simplify masks. |
| [Sampling optimization](#grid-sampling) | Precompute separable grids, gather contiguous channel vectors, and [pack compatible sampling branches](#weighted-gather-sampling). |
| [Recurrent networks](#recurrent-networks) | Unroll static sequences and combine compatible GRU projections. |
| [Operator selection](#operator-selection-and-backend-compatibility) | Select embedding lookups, avoid unused split outputs, and handle wide depthwise convolutions. |
| [Complementary optimization](#complementary-tfl-optimization) | Apply optional TensorFlow/LiteRT folding, fusion, and cleanup. |

## Optimization stages

The sections below group rewrites by purpose. Their execution order is:

1. **ONNX preprocessing.** After import, rewrite matching subgraphs while their
   logical axes and ONNX semantics are explicit.
2. **Layout analysis.** Infer physical axis orders in both modes. Only
   `experimental` attaches inferred layouts to eligible tensor types.
3. **Dialect conversion.** Lower ONNX operations to TFL operations, choosing
   implementations based on shapes, attributes, and layout constraints.
4. **Local TFL rewrites.** Simplify static indexing, apply matrix and
   transformer rewrites, clean up layouts and splits, then optimize
   [weighted Gather sampling](#weighted-gather-sampling).
5. **Optional LiteRT optimization and verified export.** By default, the driver
   runs `litert-opt` before export. If the verified export still has unused
   split outputs, the driver can [retry split cleanup](#post-export-split-check).

Steps 1–4 run in `onnx-mlir-opt --convert-onnx-to-tfl`. The driver then
runs MLIR canonicalization. With `--no-optimize-tfl`, these compiler
optimizations and verified export still run; only `litert-opt` and the
post-export retry are skipped. See [Architecture](architecture.md)
for the full pipeline and [Operator support](operator-support.md) for accepted
ONNX configurations.

## Graph simplification

### Static sequence canonicalization

A statically shaped `SplitToSequence -> SequenceAt` chain with constant split
sizes and position can be replaced with an ordinary tensor `Split`. Scalar or
vector split specifications, negative constant positions, and `keepdims`
semantics are validated before rewriting. This removes sequence values from
graphs whose selected element is known at compile time.

### High-rank static simplification

ONNX preprocessing also simplifies selected high-rank forms:

- a static prefix slice of a concatenation retains only contributing inputs;
- singleton `Unsqueeze`/`Expand`/`Reshape` chains are rebuilt at a lower rank;
- a recognized static convex-upsample composition is rebuilt from lower-rank
  gather, matrix, reduction, and depth-to-space operations.

These rewrites are shape-based and do not depend on exported node names.

### Group normalization rank reduction

Static FP32 `GroupNormalization` with per-channel affine parameters reshapes
each instance/group into a row of a rank-two tensor. Mean and variance are
computed within each row; the normalized values are then reshaped to rank
three for per-channel scale/bias before restoring the output shape. This
avoids introducing rank-six intermediates for rank-five inputs. The rewrite
runs during importer canonicalization and is also registered for direct
ONNX-to-TFL conversion. It accepts ranks 2-5, positive groups dividing the
channel count, `stash_type=1`, and matching constant or runtime parameters.

### Layer normalization without bias

For static rank-2 to rank-5 FP32 `LayerNormalization` over the last logical
axis, the compiler can emit the normalization arithmetic directly. This
requires a matching scale vector, `stash_type=1`, and unused statistics.
When bias is omitted, the result ends at the scale multiplication. No zero
bias, bias reshape, or final bias addition is needed. For rank-4 inputs, the
scale may still need a reshape to broadcast along the correct physical axis.

## Layout optimization

The default `legacy` mode uses a rank-based policy: rank-4 FP32
activations are physically channels-last, while other ranks normally
retain their ONNX order. The `experimental` mode enables conservative
per-value layout propagation so non-convolutional regions do not have to
inherit an image layout merely because a tensor has rank four. ONNX
preprocessing, matrix-rank optimization, and TFL structural rewrites run in
both modes; only the per-value layout encodings require `experimental`.

### Analysis model

The analysis records a physical-to-logical dimension permutation for each
static ranked value. It uses:

- channels-last anchors for convolution and pooling regions;
- identity-layout anchors for `MatMul` and `Gemm`;
- exact propagation through `Transpose` and singleton-only reshape changes;
- same-layout propagation through compatible elementwise operations;
- axis-aware propagation through slice, concatenate, gather, scatter,
  softmax, and reduction operations.

Unconstrained connected components receive an identity basis and are then
propagated to a fixed point. Conflicting requirements are recorded rather than
silently choosing one layout.

### When inferred layouts are used

Layout information is attached to tensor types only when the value's defining
operation and every consumer have migrated layout-aware lowering. Equal-layout
operation groups must be complete and consistent; otherwise their encodings
are removed and the established lowering path is used.

Examples of layout-aware consumers include:

| Category | Operations |
| --- | --- |
| Elementwise | Common unary and binary FP32 operations, including activation functions |
| Matrix | `MatMul`, `Gemm` |
| Convolutional | Rank-4 `Conv`, `AveragePool`, and single-output `MaxPool` |
| Shape and view | `Reshape`, `Squeeze`, `Unsqueeze`, `Transpose` |
| Axis-sensitive tensor | `Concat`, `Slice`, `Softmax`, `Gather`, `GatherElements`, `GatherND`, `ScatterElements`, `ScatterND` |
| Reduction | `ReduceMean`, `ReduceMax`, `ReduceSum` |

Lowering maps logical ONNX axes to physical TFL axes. Singleton-only reshape,
squeeze, and unsqueeze operations remain zero-copy whenever the inferred input
and output layouts agree. A logical transpose whose effect is already carried
by the type encoding is removed. Operations that require a fixed physical
layout receive explicit boundary conversions only where needed.

For rank-four FP32 `ReduceMean` on the default NHWC layout, the compiler
maps axes directly when the move from NCHW to NHWC preserves the relative
order of the reduced axes and the required output layout. For example,
the channel mean with `keepdims=1` becomes a single `MEAN` on axis 3,
without transposing the input or reshaping the result. Dropping only the
width axis would leave `N,H,C` instead of `N,C,H`, so that case still
uses logical order. Equal dimension sizes do not relax this check.

For rank-four FP32 arithmetic and Min/Max, lower-rank operands broadcast along
the logical ONNX suffix axes even when either operand has a permuted physical
layout. Lowering orders the existing operand axes and inserts only the needed
singleton dimensions. Reordering singleton axes requires only a reshape;
non-singleton axis changes use a transpose. This handles permutations that
move the logical batch axis, without expanding data or introducing rank-five
intermediates, and retains the established legacy broadcast lowering.

All experimental graph inputs and outputs retain their logical ONNX axis
order, including rank four and values lowered through the legacy fallback.
Boundary conversions are materialized when a non-identity permutation reaches
an entry argument or returned value; internal optimized layouts are retained.
Rank-4 FP32 public types carry explicit identity encodings so the implicit
NHWC fallback cannot change the interface. Checks compare axis permutations,
not just shapes, so equal-sized axes cannot hide data reordering. Direct
input/output aliases and signature port ordering are preserved. Legacy mode
continues to expose rank-4 FP32 boundaries as NHWC.

### Transposes and reshapes

A reshape preserves linear element order. A transpose generally does not.
For example, the following two transposes cancel across a change of rank:

```text
Before: [1,48,48,128]  -> Transpose [0,3,1,2] -> [1,128,48,48]
                       -> Reshape              -> [128,2304]
                       -> Transpose [1,0]      -> [2304,128]

After:  [1,48,48,128]  -> Reshape              -> [2304,128]
```

For each output element `[s,c]`, both paths read input `[0,s//48,s%48,c]`
using integer division. Matching element counts alone would not prove this.

- **Adjacent transposes:** Compose valid permutations, bypassing an inverse
  pair. A nonidentity composition requires a single-use intermediate.
- **Unit axes:** Across a reshape that only inserts or removes size-one axes,
  track the identities of the remaining axes. The chain needs at most one
  transpose and a reshape. A transpose followed by removal of unit axes can
  also move after the reshape to operate at rank four or lower.
- **Merged or split axes:** For one or more reshapes between transposes,
  compare contiguous runs and strides. Only identical linear element order
  permits a direct reshape, or a bypass if the types match. This rule needs
  static shapes, constant permutations and reshape targets, and single-use
  intermediates.

### Tiles and slices

For a constant permutation `P` and its inverse, the compiler can remap the
parameters of the middle operation instead of moving tensor data:

```text
Transpose(P) -> Tile(repeats)       -> Transpose(inverse P)  => Tile(repeats')
Transpose(P) -> Slice(begin, size)  -> Transpose(inverse P)  => Slice(begin', size')
```

The middle result must have one use. The compiler checks the constant
parameters against the physical dimensions, including positive repeat counts,
i32 bounds, and exact output shapes. A shared input transpose remains available
to other consumers.

Two consecutive static `Slice` operations can also combine by adding their
start offsets and keeping the second window's **resolved** size. For example,
`x[2:8][3:]` becomes `x[5:8]`, not `x[5:]`. A size of `-1` refers to the end
of the first window. Other users of that window keep their original slice.

### Moving layout changes through other operations

- **Pointwise arithmetic and activations:** Move transposes through FP32
  operations of rank at most four when this reduces copies without adding
  views. Preserve operand order, activation attributes, and broadcast axes.
  Move singleton-only reshapes only when the view count decreases.
- **Concat:** Hoist matching singleton reshapes from at least two single-use
  branches, optionally bypassing transposes that move only unit axes. The
  copy boundaries and source axes must agree, with no fused activation.
- **Padding:** Replace inverse transposes around `Pad` or `PadV2` with
  reordered nonnegative constant paddings. Require static FP32 tensors of
  rank at most four, an exact output shape, and a single-use padding result.
  Preserve the scalar fill value.
- **Selection:** Move a transpose through a single-use `SelectV2` of rank at
  most four only if each operand can be viewed in the target layout without
  reordering non-unit axes and broadcasting still produces the exact output.
  Preserve shared producers. Keeping the selection instead of multiplying by
  a mask preserves NaNs, infinities, and signed zeros.

### Layout diagnostics

Use `--layout-diagnostics summary` for aggregate results or
`--layout-diagnostics values` to inspect individual values. Both are read-only
and work in either mode. See the [layout policy](layout.md) and
[layout selection guide](convert-model.md#layout-selection).

## Transformers and matrix operations

### Transformer projection packing

Compatible projection branches are packed to share work and reduce repeated
view operations:

- A combined projection followed by `Split` and three compatible
  `Add`/`Reshape`/`Transpose` branches is rearranged to perform the compatible
  bias, reshape, and transpose work once before splitting. A branch-local
  scalar scale remains branch-local.
- Three compatible `MatMul` projections with constant weights are combined by
  concatenating the weights at compile time, performing one `MatMul`, and
  splitting the packed head representation afterward.

Both forms require a static rank-3 FP32 input, exactly three compatible
branches, consistent head width and batch/sequence dimensions, and the
expected single-use projection chains.

For example, the second form packs the output columns of three weight
matrices. The head counts may differ as long as the head width agrees.

```text
Before: X -> MatMul(Wq) -> Reshape -> Transpose -> Q
        X -> MatMul(Wk) -> Reshape -> Transpose -> K
        X -> MatMul(Wv) -> Reshape -> Transpose -> V

After:  X -> MatMul([Wq | Wk | Wv]) -> Reshape -> Transpose
          -> Split(head axis) -> Q, K, V
```

Packing reduces the number of matrix invocations, not the number of
multiply-adds. The weights are joined at compile time.

### Shared projections across a batch partition

Scalar gathers that cover a static batch axis exactly once can share one
constant-weight MatMul and bias addition before the gathers. Identical,
single-use LeakyReLU branches can share their activation as well. This avoids
repeated projection invocations without evaluating additional rows. The rule
requires static FP32 rank-3/4 tensors, a batch axis preceding the matrix axes,
identical weights and bias, and an exhaustive, unique partition of at most 64
indices. Incomplete selections, duplicate indices, different parameters, or
shared intermediate results retain their existing computation.

### Split bias placement

Constant biases following a last-axis split can be concatenated at compile
time and applied once before the split. This rule is independent of subsequent
head reshapes or permutations and supports unequal split widths, scalar biases,
and channel vectors with leading singleton dimensions. Each split result must
have only its bias addition as a user; biases that vary along other dimensions
are left unchanged. Dense bias materialization is bounded to avoid excessive
compile-time memory use.

The resulting `MatMul -> Add -> Split` form exposes projection bias fusion
and compatible preceding affine transforms to the optional TFL optimizer.

### Tanh-GELU recognition

Expanded tanh-GELU expressions are recognized before a generic optimizer can
absorb their final scale into downstream weights. The matcher handles both
`(0.5 * x) * factor` and `0.5 * (x * factor)`, commuted operands, and cubic
terms expressed with `Pow` or repeated multiplication. Constants, intermediate
shapes, broadcasting, and internal single-use requirements are checked.

The replacement preserves the existing tanh approximation. It does not replace
exact erf-GELU with an approximation or accept nearby coefficients. Fused and
expanded floating-point kernels need not be bitwise identical, so numerical
regression uses explicit error tolerances.

### Matrix and batch-rank optimization

During lowering and subsequent TFL cleanup, the compiler checks two patterns:

- Rank-5 and higher `MatMul` inputs are collapsed to rank-3 `BatchMatMul` when every
  leading batch dimension is positive, static, and identical across both
  operands and the result. The result is reshaped back afterward. Rank-5
  broadcasted batch dimensions retain the general form; higher-rank broadcasts
  are rejected when they cannot be reduced safely. Rank-4 inputs remain native
  because flattening them can be slower on capable backends.
- If constant permutations compose to a swap of just the last two axes,
  `BatchMatMul` can absorb the transposes into `adj_x` or `adj_y`.
  Compatible batch-flattening reshapes are rebuilt directly at rank three.

For example, when both operands have the same three batch dimensions,
two input reshapes flatten them to a single batch of 24 matrices:

```text
Before: [2,3,4,M,K] × [2,3,4,K,N] -> [2,3,4,M,N]
After:  [24,M,K]    × [24,K,N]    -> [24,M,N] -> Reshape [2,3,4,M,N]
```

### Attention and activation layout cleanup

- Collapse matching rank-4 and rank-3 attention views into one transpose
  after checking the head, sequence, width, and flattened batch dimensions.
- Remove inverse transposes around `GELU` or `Softmax`. For `Softmax`, the
  normalized last axis must stay fixed; an intervening single-element FP32
  scale without a fused activation is allowed.
- Move constant broadcast additions before a transpose when the constant
  can be reordered at compile time and the broadcast remains valid.
- Replace a `BroadcastTo` and compatible views feeding `BatchMatMul` with a
  singleton-batch operand. A bounded check verifies the exact linear index
  mapping. Any scalar scaling stays on the unbroadcast source.

## Convolution rank reduction

### Selecting a convolution kernel

Static FP32 Conv1D uses Conv2D with a singleton spatial dimension. For
Conv3D, the compiler looks for a way to process two spatial axes at a time:

- **Independent slices:** Fold a spatial axis into the batch when its kernel
  extent and stride are one, its effective padding is zero, and its input
  and output extents match. Any spatial axis can qualify.
- **Full depth:** Merge depth into channels if the kernel covers the entire
  input depth and produces one depth position.
- **Tiled depth:** Fold output-depth windows into batch and kernel depth into
  channels if the depth stride equals the depth kernel and the windows tile
  the input exactly.

The last two forms require one group, unit depth dilation, and no depth
padding. Other supported forms retain native Conv3D.

For example, with a `(1,3,3)` kernel and independent depth slices, each
batch/depth pair is one image. The compiler changes layout as needed:

```text
Before: [N,C,D,H,W]   -> Conv3D -> [N,M,D,H',W']
After:  [N*D,H,W,C]   -> Conv2D -> [N*D,H',W',M] -> restore [N,M,D,H',W']
```

The same rule applies to a singleton middle or trailing kernel axis.
A `(d,1,1)` kernel with a removable axis needs only one non-singleton
spatial kernel dimension in Conv2D.

The tiled-depth path can bypass a compatible rank-4 depth-major input chain
and pack it directly with rank-4 transpose and reshape operations, avoiding a
rank-5 or rank-6 activation before Conv2D. A following spatial-flatten and
token-transpose chain is also folded into one metadata reshape when its shapes
and permutations match exactly. Constant filter layout changes can be folded
into the stored weights by the optional TFL optimizer.

Depthwise and grouped Conv1D or removable-axis Conv3D forms use the
corresponding Conv2D lowering. Non-depthwise grouped Conv2D is emitted as one
standard builtin operation: its group count is inferred from input and filter
channel dimensions. This avoids per-group splits, kernel invocations, and
concatenation, and requires grouped-Conv2D support in the downstream backend.
Non-reducible grouped Conv3D still uses split/convolve/concatenate around
native Conv3D operations.

### Convolution channel-to-spatial shuffle

A static channel-to-width shuffle after an ungrouped FP32 Conv2D can move its
channel permutation into constant OHWI weights and bias. The matched sequence
`[N,1,L,C*S] -> [N,C*S,1,L] -> [N,C,S,L] -> [N,C,L,S] -> [N,C,1,L*S]`
then needs only a reshape and the required output-layout transpose; an
immediately following inverse transpose is canceled. Exact shapes and
permutations are checked, all replaced intermediate values must have one use,
and constant-filter copying is bounded. Runtime filters, grouped/depthwise
convolutions, shared intermediate results, and different shuffle orders are
left unchanged. The transformation preserves the convolution's attributes and
does not introduce higher-rank activations or custom operations.

## Indexing and tensor updates

### Static tensor-update recognition

General scatter lowering can require coordinate construction, gathers, sparse
updates, and several layout conversions. Statically provable update forms
are replaced with `Slice` and `Concat`:

- `Transpose -> ScatterND -> inverse Transpose` is recognized when constant
  indices describe one contiguous interval along a single logical axis.
- `ScatterElements` is recognized as a slice update when constant indices
  select the same contiguous interval for every other fully covered axis.
- `ScatterND` is recognized when its constant coordinate tuples enumerate a
  single-axis slab in row-major order, including complete trailing slices.
  Full coverage becomes the updates tensor, with a reshape if needed.

The rewrite requires static shapes, FP32 data, `reduction="none"`, compatible
update shapes, valid constant indices, and exact permutation relationships
where transposes are involved. Negative coordinates are normalized before
checking every tuple; holes, duplicates, reordered tuples, and partial coverage
on multiple axes do not match. Irregular indices and reduction forms retain
the general scatter lowering.

For example, with `X` of shape `[8,C]` and `U` of shape `[2,C]`, the
constant coordinates below overwrite two complete rows:

```text
Before: ScatterND(X, [[2], [3]], U, reduction="none")
After:  Concat(X[0:2], U, X[4:8], axis=0)
```

The two slices read only the unchanged rows. Reversing the coordinates
would change the order of the updates and invalidate this rewrite.

The rewrite uses source overwrite semantics, not the floating-point identity
`x + (u - x) = u`, which is unsafe under rounding and exceptional values.
Direct copies preserve NaNs, infinities, and signed zeros.

### Static coordinate selection

Unbatched FP32 `GatherND` with the same proven slab traversal becomes a Slice
and, if necessary, a Reshape. At the TFL stage, valid constant multidimensional
coordinates can also be linearized into rank-one indices for a rank-two
`Gather`, with reshapes restoring the original output shape. Duplicate and
irregular gather coordinates retain their ordering. Every coordinate is
checked independently before linearization; dynamic indices, oversized
inspection work, and unsupported shapes retain the existing lowering.

If constant `GatherND` coordinates visit every element exactly once in
logical row-major order, lowering can use a reshape with any necessary layout
conversions. A scalar `Gather` at constant index zero on a size-one axis can
also become a reshape when `batch_dims=0` and the physical output type matches.
A vector index does not qualify for this scalar rule.

### Compact GatherElements

Rank-two FP32/i32/i64 `GatherElements` can also eliminate a constant index table when
every row selects a contiguous window. Fixed windows become a Slice. Repeating
windows whose starting offset decreases by a constant step become two Reshapes
and two Slices: the flattened row stride is reduced by that step. The rewrite
checks every normalized index, complete row-block coverage, bounds, and i32
shape limits, and limits the copied intermediate to twice the output size.
It does not change floating-point arithmetic or add runtime index
generation. Irregular, runtime, higher-rank, and partially covered cases retain
the existing gather paths. This can trade a few inexpensive layout operations
for much smaller constants; runtime performance still requires measurement.

For runtime `GatherElements`, an explicit index broadcast that repeats the
same index across each complete trailing slice becomes a row `Gather`.
Indices shared across all batch prefixes use `batch_dims=0`; fully specified
per-prefix indices use a rank-three view and `batch_dims=1`. Normalization of
negative indices happens on the compact indices, retaining their integer
width. Partial slices, partially broadcast batch prefixes, and channel-varying
indices retain the general lowering. Shared index broadcasts remain available
to other consumers.

Constant-index rules only consume constants available at their respective stages.
Coordinates that become constant later in TensorFlow/LiteRT optimization are
not automatically revisited by the ONNX-MLIR-side rewrites.

### Grid sampling

For rank-4 FP32 `GridSample`, the compiler can replace coordinate-based
`GatherND` operations with ordinary `Gather` operations in both layout modes.
It keeps all sampling intermediates at rank four or lower.

- **Constant grid, bilinear with zero padding:** Check that every batch
  uses the same separable coordinates `(x[column], y[row])`. For in-bounds
  samples, precompute neighbor indices and interpolation weights for each
  axis, then interpolate along width and height separately. The coordinates
  need not be uniformly spaced.
- **Unrestricted runtime grid, bilinear with zero padding:** Process
  coordinate pairs together. Add two zero cells on each spatial side
  of the feature map, clamp only the lookup addresses, and
  flatten the padded map to a table of channel vectors. For padded width
  `W`, the four neighbors have offsets `0`, `1`, `W`, and `W+1` from a
  shared batch-aware index. Even distant out-of-bounds samples read padding
  without crossing batch boundaries.
- **Normalized runtime grid:** When the grid comes from `Tanh`, `Sigmoid`,
  or a constant-bounded `Clip` within `[-1, 1]`, the compiler can use a
  smaller border or omit it entirely. It follows only value-preserving
  views and permutations when checking this range. Nearest sampling rounds
  before adding the border offset to preserve ties to even. Bilinear and
  nearest sampling need no periodic reflection within this interval.
  Cubic sampling uses precomputed edge or reflection indices for the
  discrete neighbors, or zero padding, and preserves the original order
  of the 16 weighted samples.

All paths check integer bounds. The constant path limits grid inspection
and requires the horizontal intermediate to be no larger than the output.
Runtime lookup tables are limited to 64 MiB. Padded copies are also
limited to twice the output size, except for normalized grids with copies
of at most 64 KiB. Unmatched cases retain the general lowering.

**Reuse across branches.** When several grids sample the same feature map,
the lowering can expose identical operations to the optional
[LiteRT optimization stage](#complementary-tfl-optimization):

- Runtime grids with the same padding and table shape can share one
  `Pad → Reshape` chain even when their lookup indices differ.
- Separable constant grids with the same horizontal indices and weights
  can share the width interpolation. If the vertical operations also
  match, multiple named outputs can refer to the same result tensor.

Equal grid shapes alone do not imply equal coordinates. These savings
depend on which computations are identical in the lowered graph.

### Weighted Gather sampling

This rewrite matches an existing `Gather → Mul → Add` sampling pattern.
It does not require an ONNX `GridSample` node. For a single-image FP32
feature map, the compiler can remove two transposes by keeping the channels
of each sampled position contiguous. Both paths start and end in NHWC:

```text
Before: Transpose → Reshape [1,C,H*W] → Gather(axis=2) → weighted sum
        → Reshape [1,C,H',W'] → Transpose
After:  Reshape [H*W,C] → Gather(axis=0) → weighted sum
        → Reshape [1,H',W',C]
```

Each tap uses a vector of `N = H' * W'` indices to read `N` rows of
`C` channels. Its weights broadcast as `[N,1]` over the `[N,C]` result.
The rewrite preserves the index sequence and addition order. All table
consumers must match. If a weight computation has other observable uses,
the compiler preserves their shapes or leaves the chain unchanged.

For grouped correlations, the compiler can sample all channel groups
together before reducing each group independently. The two channel splits
must cover the groups in order, with identical spatial padding, sample
indices, weights, and addition trees, and no extra consumers of the
replaced branch results. For `D` samples per output position, `G` groups
and `C` channels per group, the reduction operates on `[D,H*W,G,C]`
along the last axis. This avoids a rank-five intermediate. The number of
sampled elements and floating-point arithmetic operations does not grow;
as with other changes of reduction axis, runtime rounding can differ.

### Static indices, slices, and masks

A separate post-lowering phase works on physical TFL tensor shapes in both
layout modes:

- **Constant index folding:** evaluate proven constant `i1`, `i32`, and `i64`
  indexing chains through views, tiling, concatenation, slices, broadcasting,
  integer addition, comparisons, casts, and selection. Floating-point
  arithmetic is not folded; signed addition overflow and out-of-range integer
  narrowing retain the original operations.
- **Integer bounds:** exact integer compare/select clamps with a single-use
  predicate can become `Maximum` or `Minimum`. A nonnegative lower clamp
  proves the sign; an upper clamp alone does not. Propagate bounds through
  constants, `ArgMax`/`ArgMin`, views, concatenation, casts, addition and
  multiplication. Remove negative-index checks only if the result cannot
  be negative. Possible overflow, unsafe narrowing or insufficient evidence
  retain the checks. This does not establish an in-bounds upper index.
- **Concat/Slice simplification:** when a static slice lies entirely within one
  concatenated operand, slice that operand directly, or reuse it if the slice
  selects it in full. Cross-boundary slices and fused activations are retained;
  other consumers of the concatenation are preserved.
- **Static mask elimination:** trace the selected elements of a boolean mask,
  including constant regions following a runtime-dependent concatenation. A
  provably uniform `SelectV2` condition selects its branch directly only when
  that branch has exactly the output type and shape. Runtime-dependent masks
  and branches requiring broadcasting are retained.

Only whitelisted stateless operations are removed when unused. Evaluation has
explicit rank, recursion, element-count, and work limits; exceeding a limit
skips the optimization. Shape, axis, element-type, and broadcasting checks do
not depend on model names or observed runtime inputs.

### Bounded integer division

A bounded analysis of constants, integer widening casts, views, and Min/Max
can prove `0 <= a <= A < INT32_MAX` and `b >= 1`. In that case, int64 division
uses the exact identity `a / b = a / min(b, A + 1)`: operands fit int32,
integer division computes the quotient, and an int64 cast restores the result
type. No range is assumed for graph inputs. Unproven bounds, negative
dividends, or an unrepresentable cap retain the existing general int64
division path; division-by-zero and quotient-overflow domain restrictions
remain unchanged.

### Statically padded suppression

A bounded `NonMaxSuppression` consumer can be replaced only when its complete
indexing and scatter graph proves a fixed number of slots per batch and class.
The rewrite preserves untouched padding, score thresholds, strict IoU
comparison, and deterministic index tie-breaking. Independently observable
variable-length results prevent this rewrite.

Coordinates are extracted directly, small pairwise overlap tables are shared
across classes, and masked scores are updated between unrolled selections.
Self-removal is explicit even for degenerate boxes. Quadratic workspace is
bounded; larger inputs retain linear-workspace selection. The result uses
static builtin operations of rank at most three, without runtime loops or a
substitution of native NMS kernels with different boundary behavior.

## Recurrent networks

### Static LSTM unrolling

For supported FP32 `LSTM` configurations with a fixed sequence length, the
compiler emits the time steps explicitly. At each step, two `BatchMatMul`
operations project the input and previous hidden state into four gate blocks.
The graph adds the bias, applies optional clipping to the gate inputs, and
splits the blocks for `Logistic` and `Tanh`. Elementwise multiplications and
additions update the states. `Pack` restores sequence and direction order.

A one-part input or state split is bypassed if its result has exactly the
input type and spans the full axis. Gate splits that later lose consumers
are eligible for [split cleanup](#partially-used-splits). Unrolling avoids
`While` and `TensorList` operations, but graph size grows with sequence length.

### Static GRU projection packing

Static FP32 GRUs can precompute input projections across all time steps by
flattening time and batch into matrix rows. Update/reset gate projections and
their sigmoid are combined, while the candidate gate remains separate to
preserve both `linear_before_reset` equations. Constant row slices and an equal
`Split` expose the results without introducing variable-split boundaries for
each gate. Execution remains statically unrolled with ordinary TFL builtins;
no recurrent, control-flow, or custom operator is introduced.

The rewrite preserves direction, initial states, bias placement, clipping,
and output ordering. Sequences shorter than three steps and projections above
a 4 MiB aggregate FP32 storage budget retain the previous lowering. The budget
limits the additional full-sequence projections, not total runtime memory.
Numerical tests cover both layouts, both reset forms, all directions, and
optional TFL optimization and runtime delegation. Floating-point matrix kernels
may produce small rounding differences; speedups remain backend-dependent.

## Operator selection and backend compatibility

### Constant embedding table selection

An axis-zero `Gather` from an immutable FP32 matrix `[V,D]` can use the
builtin `EmbeddingLookup` when `D >= 128`, its indices are runtime i32/i64
tensors, and its static shapes fit the runtime's integer limits. Negative
axes are normalized before matching. The width threshold is a conservative
operator-selection policy, not a claim that all wide tables are learned
embeddings. Narrow tables, runtime data, other axes and data types, constant
indices, and empty or oversized shapes retain their existing lowering.

Indices are flattened to rank one and converted to i32. Before narrowing i64,
values outside `[-V,V)` are mapped to out-of-range sentinels so truncation
cannot turn an invalid lookup into a valid row. Negative-index normalization
also avoids overflow in unselected arithmetic branches. The result is reshaped
and layout-converted as needed, preserving both layout modes' public contracts.
If an integer maximum with a nonnegative constant proves indices nonnegative,
the redundant negative-index normalization is omitted; upper-bound protection
before i64 narrowing is retained.

The original weight buffer is reused; matching does not inspect or copy its
elements. Indices that are already constant follow the static gather path.

This selects a builtin with hybrid quantized-table support; it does not
quantize weights. Generated tables remain FP32. Subsequent weight quantization
requires compatible tooling and separate numerical validation. Additional
index casts or reshapes can increase operator count, so latency should be
measured on the intended runtime rather than inferred from graph size.

### Equal-split selection

ONNX `Split` initially lowers to TFL `Split` for equal, positive widths and
`SplitV` for unequal or empty partitions. The axis follows the physical layout.
Backends that only support equal splits can then accelerate eligible cases.

### Partially used splits

Some backends require every result of `SPLIT` or `SPLIT_V` to have a consumer.
The compiler emits one `SLICE` per used partition and shares it across that
partition's consumers. A model output counts as a use. Fully used splits
stay intact.

```text
Before: SPLIT_V(X, widths=[2,3,4], axis=1) -> A, unused, C
After:  A = X[:,0:2]
        C = X[:,5:9]
```

The offset of `C` includes the skipped width of three. The rewrite checks
static FP32 inputs of rank 1–5, a constant physical axis, known partition
widths, exact coverage, and matching result shapes. A used partition must
be nonempty. This rule also covers splits introduced by lowering.

### Wide depthwise convolutions

FP32 depthwise convolutions with more than 4,832 output channels use a single
builtin Conv2D instead of DepthwiseConv2D. This avoids a zero-step loop in
affected native FP32 depthwise runtime kernels whose fixed accumulator holds
4,832 values; it is a runtime compatibility policy, not a TFLite format limit.
The group count is inferred from the input and OHWI filter shapes (or remains
one for a single input channel). The policy applies to Conv1D, Conv2D, and
removable-axis Conv3D lowering in both layout modes, including depth multipliers
greater than one. For constant filters, the default TFL optimization stage
can fold filter reordering. This path introduces no per-group splitting,
concatenation, or additional activation rank.

Smaller depthwise convolutions retain their existing lowering. As with other
grouped convolutions, the target backend must support implicit Conv2D groups;
performance depends on its kernels and should be measured on that backend.

## Complementary TFL optimization

The default `litert-opt` pipeline runs `tfl-optimize-batch-matmul` and
`tfl-optimize`, followed by `canonicalize`, `cse`, and `symbol-dce`.
It can fold constant expressions, turn eligible rank-2 `BatchMatMul`
operations with constant right-hand weights into `FullyConnected`, and
fuse compatible bias and activation operations.

Common subexpression elimination (`cse`) reuses identical computations,
such as the shared interpolation in [grid sampling](#grid-sampling).
By contrast, the compiler's [grouped sampling rewrite](#weighted-gather-sampling)
combines **different channel slices** that use the same indices and weights.
That rewrite runs before `litert-opt` and remains active with `--no-optimize-tfl`.

### Post-export split check

LiteRT folding can remove a consumer after the compiler's initial split
cleanup. For example, folding a product with a zero initial cell state can
leave an LSTM forget-gate output unused.

With LiteRT optimization enabled, the driver checks the verified FlatBuffer's
main graph for partially used splits. If any remain, it runs only the split
rewrite on the optimized TFL IR and verifies a separate export. It accepts
the candidate only if verification succeeds and fewer splits have unused
outputs. Otherwise, it keeps the original verified export. This retry does
not rerun the entire optimization pipeline.

## Safety and fallback behavior

Layout and indexing rewrites preserve element mappings. Arithmetic recognition
preserves the specified operator formula and approximation mode; it is not a
promise of bitwise equality between different floating-point kernels. No rule
depends on model names or profile-guided assumptions. Depending on the pattern,
matching requires:

- static ranked tensors and exact element types;
- constant permutations, shapes, axes, or indices;
- explicit shape equality and element-count checks;
- compatible broadcasting and reduction semantics;
- single-use intermediate values before destructive folding;
- overflow checks when dimensions are multiplied or narrowed.

If a proof fails, the pattern does not rewrite the graph. The operation then
uses its established lowering or causes normal full-conversion failure if the
configuration is unsupported.

The local TFL passes restrict which operations they visit. Static indexing
has its own evaluation budgets. Matrix and transformer rewrites start at
`BatchMatMul` and `Transpose`; layout cleanup also handles slices, reshapes,
gathers, concatenations, and splits. These local passes disable general
folding, constant common subexpression elimination, and region simplification.

## Regression testing

MLIR tests check graph structure and rejected matches. The following
end-to-end tests also exercise exported models. Links point to the source
repository; use the revision matching your compiler when running tests.

| Test | Selected coverage |
| --- | --- |
| [Layout cleanup](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_layout_cleanup.py) | Transposes, tiles, slices, merged or split axes, equal extents, and shared branches. |
| [Pointwise layouts](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_pointwise_layouts.py) | Broadcasting, singleton views, padding, and fused activations. |
| [Permuted broadcasts](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_permuted_broadcast.py) | Lower-rank operands and rank-4 permutations, including equal extents. |
| [ReduceMean layout](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_reduce_mean_layout.py) | Rank-4 axis combinations, negative axes, both `keepdims` settings, and output order. |
| [Transformer rewrites](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_transformer_rewrites.py) | Split bias placement and tanh-GELU recognition. |
| [Layer normalization](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_layer_normalization.py) | Omitted, constant, and runtime bias across ranks 2–5. |
| [Group normalization](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_group_normalization.py) | Rank reduction and channel parameters. |
| [Convolution and projections](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_conv_projection_cleanup.py) | Channel shuffles and shared projections. |
| [Wide depthwise convolution](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_wide_depthwise.py) | Kernel selection near the channel threshold and runtime compatibility. |
| [Static updates](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_static_grid_updates.py) | Regular and irregular coordinates and exact copies of exceptional values. |
| [Static indexing](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_static_index_optimizations.py) | Index folding, overflow, shared slices, and masks. |
| [Grid sampling](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_grid_sample_optimizations.py) | Constant and runtime grids, coordinate bounds, padding modes, fallback paths, and tensor ranks. |
| [Gather sampling](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_gather_sampling.py) | Row sampling, grouped correlation, negative indices, and unequal or shared branches. |
| [Index layout](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_index_layout_cleanup.py) | Broadcast gathers, masked selection, and integer division bounds. |
| [Padded suppression](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_static_padded_nms.py) | Thresholds, ties, degenerate boxes, workspace limits, and rejected patterns. |
| [GRU projections](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_gru_projections.py) | Reset equations, directions, and projection packing. |
| [Embedding lookup](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_embedding_lookup.py) | Table selection, negative indices, and integer narrowing. |
| [Split partitions](https://github.com/FlashUnlimited2019/onnx-mlir-to-tflite/blob/main/test/e2e/run_split_live_partitions.py) | Used and unused partitions before and after LiteRT optimization. |

For a new model, [compare inference outputs](convert-model.md#numerical-validation)
using the same layout mode as conversion. Measure latency on the intended
backend: a smaller graph does not necessarily execute faster.

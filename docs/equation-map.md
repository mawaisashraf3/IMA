# Code-to-equation map

The equation numbers follow R2. [Model notes](model.md) give further parameters for the shared backbone, filter and dispatch example. Equation (32) maps to `operating.compare_operating_points` and `choose_threshold`. The code maximizes pooled validation F1 over 19 cutoffs, resolves ties by distance to 0.50 and then by greater cutoff, and freezes the selection before evaluating the holdout.

| Equations | Implementation | Operation and constraints |
| --- | --- | --- |
| 1 | `data.targets`, `LaneData` | Normalize native coordinates, average repeated heights, interpolate within support and order by bottom x after any horizontal flip. A missing row has a zero coordinate placeholder and a false mask. |
| 2–5 | `model.Restore`, `data.make_fog` | Generate paired scattering using a vertical depth proxy. The inverse divides by transmission bounded below by 0.15. A sigmoid gate blends the observed and clipped inverse images. Holding estimates fixed, the input sensitivity is at most 1/0.15. |
| 6–8 | `model.RowLaneNet.encoder` | Swin patch embedding, regular and shifted attention with relative-position bias, and stage merging. Each block applies normalized residual attention and a GELU feedforward map. |
| 9–10 | `model.RowLaneNet.pool_rows`, `forward` | Project and bilinearly sample four scales. Softmax is over encoder stages. One weight per stage and row is shared across the horizontal bins. |
| 11–12 | `model.RowLaneNet.forward` | The moment comparator uses means and first signed moments. Both heads use sigmoid presence and a bounded scale of 0.005–0.150 image widths. |
| 13–15 | `spatial.SpatialHead.forward` | A width-three convolution constructs row context. Each slot adds a learned query. A pointwise affine map forms keys. Scaled dot products and a quadratic penalty with width 0.15 yield logits. Softmax is over bins. The mean gives continuous position and the same distribution gathers features for presence and scale. |
| 16–18 | `spatial.spatial_loss`, `model.objective` | Linearly split the target between adjacent bins, preserving the coordinate as the target mean. Average masked cross-entropy and smooth L1 of visible row increments. Coefficients are 0.15 and 0.50, with slope transition at 0.02. |
| 19–22 | `model.objective`, `experiment.train` | Weighted BCE plus masked Laplace likelihood and paired/identity terms. Denominators floor at one. Clip global gradient norm at one, update with AdamW and decay the learning rate on a single cosine schedule. |
| 23–27 | `tracking.RowTracker` | Constant velocity per row, white acceleration covariance, scale-derived observation variance 2b², innovation gate, Joseph covariance update and expiry. Propagated observations have no fresh contribution. |
| 28–31 | `tracking.reliability`, `advisory.policy`, `verify`, `plan` | Average fresh support p exp(−b/η) over rows and then the two strongest slots. Policy bands define a base envelope. Typed constraints preserve or tighten it. Exact finite enumeration compares review and feasible continuation. |

With J rows, D bins, C feature channels and K slots, the spatial key projection costs O(JDC²), affinity and feature aggregation O(KJDC), and the joint readout O(KJC²). Attention logits occupy O(KJD) memory. The moment comparator costs O(JDC+JC²+JCK). Both incur the shared Swin encoder and multiscale projections.

The categorical distribution and the Laplace scale represent different quantities. Distinct bin distributions can have the same mean. Two peaks can place the expected coordinate between markings. The interpolated bin objective constrains local support during training without guaranteeing unimodality. The Laplace scale is learned on conditional residuals. Its coverage diagnostic measures the fraction of labelled rows within one scale. A correct Laplace model yields 1−exp(−1) expected coverage under the assumed residual distribution.

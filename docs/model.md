# Mathematical model and algorithm

| Step | Definition | Implementation |
| --- | --- | --- |
| Target | J rows from 0.35 to 0.98. Normalize y by H−1 and x by W−1. Interpolate within the support; assign slots by bottom endpoint x. | `data.targets` |
| Paired augmentation | D(y)=0.2+0.8(1−y), T=exp(−βD), β~Uniform(0.35,1.8). Simulate I=TJ+(1−T)A with per-channel A~Uniform(0.7,0.95). | `data.make_fog` |
| Restore | 3×3 stride-two RGB→16 convolution, GELU, 3×3 stride-two depthwise convolution, 16→16 pointwise projection and GELU. Local transmission and gate logits have biases 2 and −1. T̂=0.15+0.85σ(t), Â=σ(Linear(mean(F))), Ĵ=clip(Â+(I−Â)/T̂), Ĩ=(1−g)I+gĴ. | `model.Restore` |
| Encode | Patch size 4; windows have side 4 or 7. Per head attention softmax(QKᵀ/√d+B+M)V uses position bias B, shift mask M and head width d. Pre-norm residual attention and MLP blocks alternate regular and shifted windows. | `model.RowLaneNet.encoder` |
| Fuse | Project each of 4 stages to C channels and sample 8 horizontal bins on J rows. Stage logit a is a learned affine function of stage row mean and row mean transmission. Softmax across stages, sum stage samples with these weights. Reduce bins via channel-wise mean or lateral first moment. | `model.RowLaneNet.pool_rows`, `forward` |
| Decode | Row kernel length 3, GELU, pointwise map to 3K outputs for K slots. Probability σ(z), position σ(u), scale b=0.005+0.145σ(v). | `model.RowLaneNet.head`, `experiment.decode` |
| Optimize | Weighted cross-entropy with positive weight 2 plus 0.25 times masked Laplace NLL, abs(x−μ)/b+log(2b). Paired loss weight 0.5 multiplies RGB and transmission MAEs plus 0.25 airlight MAE. Clear identity MAE weight 0.1. Per-subset means are zero when the subset is empty. | `model.objective`, `experiment.train` |
| Filter | State [x,v]ᵀ, F=[[1,Δ],[0,1]], H=[1,0], Q=0.01[[Δ³/3,Δ²/2],[Δ²/2,Δ]]. P₀=diag(0.01,0.04). R=max(2b²,10⁻⁵). With S=HP⁻Hᵀ+R, accept when p≥0.5 and innovation²≤6.635S. Apply Joseph covariance update. Expire after two missed/rejected updates. | `tracking.RowTracker` |
| Summarize | Average fresh p exp(−b/0.04) across all rows per slot. Average the largest two slot scores (zero padding). | `tracking.reliability` |
| Verify | Policy bands start at scores 0, 0.25 and 0.55 with caps 0, 25 and 45 km/h. Only the high band permits lane change. Low band requires review. Validate exact JSON fields, reject relaxation, and retain review on zero speed. | `advisory.policy`, `verify` |
| Optimize | Enumerate review at a cost of 900 s, plus feasible continuation choices v∈{10,15,…,45}, c∈{0,1} if review is optional. Continuation cost for distance d in km is 3600d(1−0.2c)/v+12c. | `advisory.plan` |

The bounded restoration inverse has conditional input sensitivity at most
1/0.15 when its estimated parameters are held fixed. Fusion is convex at each
row and bin. Given a positive scale, the Laplace NLL balances residual weight
and log spread. The conditional variance 2b² connects training to tracking.
Score and rule calibration remain empirical questions. Accepted proposals
cannot increase either cap or remove mandatory review, so their feasible set
is a subset of the base set.

## Algorithm

```text
audit acquire-group, path and decoded-pixel splits
for each epoch:
    sample seeded flip and fog for eligible frames
    interpolate targets into ordered row slots
    restore frames, encode four scales, and fuse sampled rows
    update parameters with clipped AdamW gradients and cosine schedule
    evaluate validation loss and atomically save strict improvements
load selected weights
for each frame:
    predict present rows, coordinates and position scales
    optionally apply predict, gate, update and expire for one clip
    score only freshly observed rows, aggregate two best slot supports
    if advisory requested, verify typed proposal against base policy
    enumerate feasible review and continuation actions
```

The nonconvex training procedure promises a finite reproducible schedule under
comparable conditions. The finite dispatch enumeration finds a global minimum
over its explicit alternatives. With stage width c, n padded tokens and square
window side M, encoder block cost is O(nc² + nM²c); decoder projection is
O(CΣ nₗcₗ), sampling and fusion O(4J·8·C), row head O(JC²+JCK), and optional
tracking O(JK). Evaluation matching is O(K²J + K³).

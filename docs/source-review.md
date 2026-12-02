# Civil Engg implementation review

The reference is [Civil-Engg](https://github.com/mawaisashraf3/Civil-Engg). We
reviewed the local Git objects at
[7c71d66](https://github.com/mawaisashraf3/Civil-Engg/commit/7c71d666a894db3a644b016ee3ce86c831767a5c)
and checked the published documentation and verification commit
[6692653](https://github.com/mawaisashraf3/Civil-Engg/commit/6692653b634351237137826ab5ed491f78ba9789).

- The original `rmldnet/models` pipeline uses a strided scattering estimator,
  a hierarchical Swin encoder, a top-down decoder with projected feature maps,
  and a dense foreground and embedding readout. The published README also
  documents centreline outputs. Visibility-derived weights are applied to
  multiscale features before dense concatenation.
- The training path combines supervised segmentation, discriminative
  embedding and overlap losses with optional paired restoration. Per-pixel
  readout can represent irregular markings, but grouping and fitting
  introduce additional hyperparameters and postprocessing.
- Its inference path decodes polylines and associates detections before
  Kalman updates. The dataset modules convert native labels to canonical
  records, and evaluation includes artifact audits, matching and native
  TuSimple scoring. These conventions motivated the independent acquisition
  audit and documented score scope in this implementation.
- The IMA decoder samples a fixed row grid from four scales before mixing.
  It predicts ordered slots directly and trains a conditional Laplace error
  scale. That same scale determines measurement variance in an optional
  row filter. The model accepts the reduced expressiveness of the row
  representation in exchange for predictable readout and explicit uncertainty.
- The offline dispatcher adds a typed constraint set, monotone verifier and
  finite decision model. It consumes fresh support and does not expose any
  vehicle control interface.

Original verification reports belong to the dense implementation. The new
results use a separately trained architecture and its own common-grid metric.

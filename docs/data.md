# Manifest and evaluation

Each UTF-8 JSONL row holds one image and its native pixel-space lane polylines.
Example schema with illustrative coordinates:

```json
{"image":"clips/drive-42/20.jpg","group":"drive-42","domain":"clear","lanes":[[[823,355],[697,525],[623,680]],[[911,355],[1008,642]]]}
```

- `image` resolves relative to the data root. The image remains in its original
  pixel coordinate convention, and is decoded as RGB before resizing.
- `group` is the acquisition identifier used to prevent cross-split leakage.
  Where several records are from one drive, assign the same identifier even
  if the archive labels frames as different clips or uses different paths.
- `domain` is `clear` for inputs eligible for artificial fog and identity
  supervision or `adverse` for observed adverse conditions without clear mates.
- `lanes` includes zero or more lane polylines. An ordered regression target
  uses one horizontal position per sampled row. Use continuous polyline segments
  compatible with this assumption. A curve with out-of-range points can lose
  usable support. Too many eligible lanes raise a configuration error.
- TuSimple uses `raw_file`, `lanes` and `h_samples` from the official coordinate
  annotations. CULane resolves each split-list image to a same-stem `.lines.txt`.
- BDD100K accepts original Scalabel frames or the mirror's per-image JSON objects
  assembled in a list. Use `--image-prefix images/100k/train` for original train
  labels. Closed geometries and crosswalk or transverse annotations are excluded.
  A cubic Bézier segment is sampled at twelve equal parameter intervals. With
  `--domain auto`, clear, partly cloudy and overcast frames are eligible for fog
  simulation. Other and unknown conditions retain their observed imagery.
  The labelled public validation partition may be divided into local validation
  and holdout groups for research. Report that split separately from official scores.
- For FoggyLane, each acquisition JSONL record supplies `image`, `group` and
  exactly one of `lanes` or `annotation` (a relative `.lines.txt` path). Use
  `convert foggylane ... --domain adverse`, based on the author-provided splits.
- Train audits decoded RGB hashes across splits and paths globally. Audit all
  data including test with the `--test` argument. Hashes detect exact duplicates;
  the acquisition split is responsible for related frames.
- Evaluation computes one-to-one maximum-cardinality matching on a common grid.
  A match needs ≥0.5 close-over-union rows at ≤0.025 image-width tolerance and
  each curve must span at least two rows. This score differs from the native
  TuSimple and CULane leaderboards. Use upstream evaluators for native claims.
- Give `predict --dt SECONDS` images from one ordered clip, with a fixed frame
  interval, and run a separate invocation per clip. Omitting the flag prevents
  temporal propagation. Overlays join consecutive present rows.

For archive-scale BDD100K start from `configs/bdd-standard.json` and check
how many row-supported markings occur per image before choosing the slot cap.
Use `configs/standard.json` for TuSimple, CULane and FoggyLane and review the
slot count and resolution with the actual label geometry before training.

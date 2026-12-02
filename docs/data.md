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
- TuSimple and CULane native adapters convert straight polyline coordinates.
  CULane resolves the same-stem .lines.txt file. The BDD adapter accepts only
  linear vertices in supported JSON lane categories and rejects curves requiring
  native interpolation. Convert curved labels using the dataset geometry tooling
  and store the sampled polylines in JSONL. For FoggyLane, supply JSONL from its
  supplied annotation representation. Review the group and domain assignments.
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

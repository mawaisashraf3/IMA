# Verification records

`spatial-studies/` contains saved metrics, selected epoch, per-frame matched
counts, training history and SHA-256 checkpoint digests. Local weights and
overlays are in `runs/`. Source images and binary weights are excluded from Git.

| Benchmark samples (train / validation / holdout) | Observed-image spatial F1 | Observed-image moment F1 | Evidence |
| --- | ---: | ---: | --- |
| TuSimple initial (8 / 4 / 4) | 0.000 | 0.064 | Three seed mean on the same four test images. |
| TuSimple expanded (48 / 16 / 24) | 0.011 | 0.017 | One seed. Test frames from the benchmark list as available in the pinned mirror. |
| BDD100K (32 / 12 / 12) | 0.000 | 0.000 | One seed. Local validation and holdout are disjoint samples from the public validation partition. |

The observed BDD100K MAE was 0.156 image widths versus 0.196 for the moment
comparator. The spatial decoder produced zero eligible instances at the fixed
presence cutoff. Across datasets, differing acquisition groups, lane semantics,
training schedules and resolution choices limit attribution. These counts use
common-grid instance scoring and cannot be read as official benchmark scores.

See the [dataset status](../docs/dataset-status.md) for outstanding experiments.

- `pilot-clear.json`, `pilot-stress.json`, `pilot-provenance.json` and
  `pilot-history.jsonl` describe the first real-image CPU run with seed 42.
  Neither condition matched any of the 15 held-out lanes under the common-grid
  matching rule. Stress uses paired generated fog on the same four images.
- `tusimple-provenance.json` records where the 16 frames came from and their
  hashes. Dataset images and annotations are obtained from the dataset source.
- `ablation.json` contains four variants and three independent seeds on the same
  four test frames. Its paired standard deviations describe seed variation on
  those frames. Generalization and significance need larger acquisition splits.
- `controlled-checks.json` contains the generated tracking sequence summary and
  ten structured verifier scenarios. The oracle tracker receives the noise
  scale used by the simulator. The timing excludes language models, networking,
  camera input and perception.

The earlier eight-bin real-image runs used a Windows CPU on Intel Core i5-5300U, PyTorch CPU,
two threads, random initialization and 45 epochs. No full-dataset run,
operational deployment or live language interface was evaluated.

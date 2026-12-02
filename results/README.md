# Verification records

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

The real-image runs used a Windows CPU on Intel Core i5-5300U, PyTorch CPU,
two threads, random initialization and 45 epochs. No full-dataset run,
operational deployment or live language interface was evaluated.

# Spatial attention for lane detection and dispatch advisory

This project implements bounded restoration, four-stage Swin encoding, adaptive row
fusion and slot-conditioned lateral attention. It estimates position from a horizontal
distribution and reads out presence and Laplace scale. Optional tracking weights
observations using that scale. An offline dispatcher verifies structured restrictions.

In a real-image CPU pilot with 8 training, 4 validation and 4 test frames, the compact
model matched **0 of 15** test lanes under the common-grid score. The pilot verifies
execution and documents a failure to generalize. The generated sequence and structured
verification checks are in [results](results/README.md).

## Install

Use Python 3.12 in a virtual environment. CPU instructions:

```console
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m ima_lanes --help
python -m unittest discover -s tests
```

For CUDA, install the matching torch/torchvision wheels for the device and
pass `--device cuda` to training, evaluation and prediction.

## Reproduce the paired studies

The dataset downloaders record source paths, hashes and selection seeds. Apply the
respective benchmark terms. The loaders also accept local annotated archives.
`--system-curl` uses the operating system TLS trust store if the Python trust store
cannot reach the mirror.

```console
python -m scripts.prepare_tusimple_subset data/tusimple-expanded --counts 48 16 24
python -m scripts.prepare_bdd_subset data/bdd-pilot
python -m scripts.prepare_culane_subset data/culane-pilot --system-curl
python -m scripts.spatial_study configs/tusimple-expanded.json data/tusimple-expanded data/tusimple-expanded/ima-train.jsonl data/tusimple-expanded/ima-val.jsonl data/tusimple-expanded/ima-test.jsonl runs/tusimple-expanded
python -m scripts.spatial_study configs/bdd-pilot.json data/bdd-pilot data/bdd-pilot/ima-train.jsonl data/bdd-pilot/ima-val.jsonl data/bdd-pilot/ima-test.jsonl runs/bdd-pilot
python -m scripts.spatial_study configs/spatial-pilot.json data/tusimple data/tusimple/ima-train.jsonl data/tusimple/ima-val.jsonl data/tusimple/ima-test.jsonl runs/spatial-pilot --seeds 42 43 44
python -m scripts.plot_spatial_study runs figures/paired-decoder-results.png
```

Each run trains a spatial and moment readout at the same bin count, backbone,
and seed. It saves a best-validation checkpoint, training history and validation
and held-out metrics. See the [equation map](docs/equation-map.md),
[dataset guide](docs/data.md) and [results](results/README.md).

## Reproduce the original 16-frame pilot

The prior project supplies a digest-checked 16-frame downloader. Execute it
from a checkout of Civil-Engg that contains the script, keeping the dataset
and downloaded labels outside version control. The dataset and its terms
are available via [TuSimple](https://github.com/TuSimple/tusimple-benchmark/issues/3).

```console
python path/to/Civil-Engg/scripts/prepare_tusimple_pilot.py --output data/tusimple
python -m ima_lanes convert tusimple data/tusimple data/tusimple/train.jsonl data/tusimple/ima-train.jsonl --domain clear
python -m ima_lanes convert tusimple data/tusimple data/tusimple/val.jsonl data/tusimple/ima-val.jsonl --domain clear
python -m ima_lanes convert tusimple data/tusimple data/tusimple/test.jsonl data/tusimple/ima-test.jsonl --domain clear
python -m ima_lanes train configs/pilot.json data/tusimple data/tusimple/ima-train.jsonl data/tusimple/ima-val.jsonl runs/pilot --test data/tusimple/ima-test.jsonl
python -m ima_lanes evaluate runs/pilot/best.pt data/tusimple data/tusimple/ima-test.jsonl runs/pilot/clear.json --overlays runs/pilot/failures
python -m ima_lanes evaluate runs/pilot/best.pt data/tusimple data/tusimple/ima-test.jsonl runs/pilot/stress.json --stress
python -m ima_lanes predict runs/pilot/best.pt runs/pilot/predictions.json image.jpg --overlays runs/pilot/predictions
python -m scripts.cpu_checks
python -m scripts.ablate configs/pilot.json data/tusimple data/tusimple/ima-train.jsonl data/tusimple/ima-val.jsonl data/tusimple/ima-test.jsonl runs/ablation --seeds 42 43 44
```

Run outputs are written under a fresh directory. Each better validation checkpoint
atomically replaces `best.pt`. The checkpoint stores model weights, configuration,
epoch and validation loss. It can be loaded for inference and evaluation. Start
an independent run to train a changed model.

## Use another split

See the [manifest contract](docs/data.md). Supply independent acquisitions for
training, validation and test. The standard configuration is a larger Swin-T
starting point with random initialization. Choose the resolution and row range
with regard to camera geometry. Use fixed train and validation splits and a
held-out test set. The common-grid metric has its own matching rules.

## Offline advisory example

Save a two-field proposal as a shell argument. The following form works in
shells that preserve JSON inside single quotes:

```console
python -m ima_lanes advise 0.72 1.2 --proposal '{"speed_kmh":20,"allow_lane_change":false}'
```

When a proposal violates the schema or attempts to relax a restriction, the
original envelope is retained. The model's score is uncalibrated; the speed
bands and costs belong to the illustrative scenario. See [model and
pseudocode](docs/model.md), [architecture](figures/architecture.svg), and the
[reference implementation review](docs/source-review.md).

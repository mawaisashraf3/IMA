# Spatial attention for lane detection and uncertainty-aware dispatch

IMA is a Python research implementation for estimating visible lane boundaries from road images, tracking the estimates in short clips, and evaluating a finite offline dispatch policy. It studies two questions. Does retaining horizontal feature structure improve an ordered lane readout? How much does the selected presence cutoff change instance matching when the learned coordinates are fixed?

[R3 extended experiments](docs/r3-experiments.md) add longer training, epoch-level accuracy and objective traces, held-out comparisons, row confusion matrices and uncertainty coverage. The [archived R3 records](results/r3) regenerate the publication figures independently of model training.

[R4 structured support](docs/r4-experiments.md) adds linear-time interval decoding, validation-only profile selection, checkpoint-bound inference and 72-epoch experiments on enlarged TuSimple and BDD100K partitions. The [R4 records](results/r4) contain all candidate scores and the independent same-cutoff controls.

[Method](#method) · [Installation](#installation) · [Data](#datasets-and-splits) · [Training](#training-validation-and-testing) · [Inference](#inference-and-dispatch) · [Results](#experimental-evidence) · [Repository map](#repository-map) · [Troubleshooting](#troubleshooting) · [Citation](#citation)

![Architecture of the spatial lane decoder and offline dispatch model](figures/architecture.svg)

## Research problem and contributions

An observed boundary may be absent from individual image rows because of occlusion or limited annotation support. For a fixed vertical row grid, the estimator predicts a presence score, horizontal coordinate and conditional position-error scale for each ordered lane slot and row. The implementation introduces slot-conditioned spatial attention, interpolated bin supervision, adjacent-row increment supervision and a validation-selected operating point. A separately testable offline policy reduces fresh evidence to a constraint envelope and evaluates a structured manager proposal against it. Civil-Engg provided technical background for the research question. The comparative records here come from IMA runs.

## Method

1. Resize and normalize the image. Convert annotated paths to image-relative coordinates, sort lanes from left to right at their lowest annotated points and interpolate only over supported rows.
2. Apply bounded scattering inversion with a learned residual gate. Simulate scattering for eligible clear training frames while retaining their coordinates.
3. Encode four feature stages with a shifted-window vision transformer. Project and bilinearly sample each stage, and fuse the sampled rows using stage weights that depend on content and estimated transmission.
4. Preserve horizontal samples until the slot-specific query evaluates them. Let $Z_{jd}$ be the fused sample at row $j$ and bin $d$, let $c_j$ denote row context, and define $q_{kj}=c_j+e_k$ for slot embedding $e_k$. The key $\kappa_{jd}$ is a pointwise map of $Z_{jd}$.

   $$
   s_{kjd}=\frac{q_{kj}^{\mathsf{T}}\kappa_{jd}}{\sqrt C}
   -\frac12\left(\frac{\xi_d-r_{kj}}{0.15}\right)^2,
   \qquad \pi_{kjd}=\operatorname{softmax}_{d}(s_{kjd}),
   \qquad \mu_{kj}=\sum_d\pi_{kjd}\xi_d.
   $$

   $C$ is channel width, $\xi_d$ is the bin coordinate, and $r_{kj}$ is a learned offset from the slot anchor constrained to the image interval. The same weights gather features for the presence and Laplace scale heads. The moment comparator collapses each row into feature means and signed moments before predicting the slots.
5. Optimize weighted presence loss, masked Laplace position likelihood and applicable restoration losses. The spatial head adds interpolated-bin cross-entropy and a smooth loss on labelled adjacent-row increments. AdamW, gradient clipping and cosine learning-rate decay are shared by the paired heads.
6. Decode at the fixed 0.50 experimental cutoff. The operating-point study also evaluates a validation-selected cutoff from 0.05 to 0.95 in steps of 0.05. It maximizes pooled validation F1, then chooses the nearest cutoff to 0.50 and finally the higher cutoff in a tie. The held-out figures use that frozen rule.
7. For a short clip, optionally propagate a two-state image-row filter with observation variance $2b^2$ from the predicted Laplace scale $b$. The dispatcher summarizes freshly updated rows, sets a finite policy envelope and chooses the lowest-cost feasible action.

The [mathematics and code correspondence](docs/equation-map.md) links each model step to its implementation. [Model and policy details](docs/model.md) specify the constants, assumptions and computational complexity.

## Installation

Use Python 3.12. From the repository root on Windows PowerShell:

~~~powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m ima_lanes --help
python -m unittest discover -s tests
~~~

On Linux or macOS, activate with `source .venv/bin/activate`. For a supported CUDA environment, use matching PyTorch and torchvision builds for the device and choose `--device cuda` at execution. Published pilot results use Windows CPU with two PyTorch threads and checkpointed seeds and configurations.

## Datasets and splits

| Dataset | Adapter | Executed protocol |
| --- | --- | --- |
| TuSimple | Native sampled coordinates in JSON Lines | 8/4/4 frames, three paired seeds, and 48/16/24 frames, one paired seed |
| BDD100K | Native lane paths, including sampled cubic curves | 32/12/12 frames, one paired seed. Local validation and test were independently drawn from the publicly labelled validation partition |
| CULane | Native split lists and matching coordinate files | Acquisition incomplete after repeated mirror timeouts |
| FoggyLane | Image, acquisition group and original coordinate annotations | Verified image and annotation archive required |

The three split counts are training, validation and held-out frames. Downloaders record source revisions, selections and image digests. Use the applicable dataset terms. See the [manifest contract and local-archive instructions](docs/data.md) and [dataset execution register](docs/dataset-status.md).

~~~powershell
python -m scripts.prepare_tusimple_subset data/tusimple-expanded --counts 48 16 24
python -m scripts.prepare_bdd_subset data/bdd-pilot
python -m scripts.prepare_culane_subset data/culane-pilot --system-curl
python -m ima_lanes convert foggylane data/foggylane path/to/native-train.jsonl data/foggylane/ima-train.jsonl --domain adverse
~~~

The original 16-image IMA pilot uses the earlier published [source selection and hashes](results/tusimple-provenance.json). For a local archive, run `convert` independently for each partition. Maintain disjoint acquisition groups and include a test manifest at training time so operating-point evaluation can confirm its provenance.

## Training, validation and testing

Run a same-seed paired comparison:

~~~powershell
python -m scripts.spatial_study configs/tusimple-expanded.json data/tusimple-expanded data/tusimple-expanded/ima-train.jsonl data/tusimple-expanded/ima-val.jsonl data/tusimple-expanded/ima-test.jsonl runs/tusimple-expanded
~~~

For a single configured study, use `train` and `evaluate`:

~~~powershell
python -m ima_lanes train configs/tusimple-expanded.json data/tusimple-expanded data/tusimple-expanded/ima-train.jsonl data/tusimple-expanded/ima-val.jsonl runs/single --test data/tusimple-expanded/ima-test.jsonl
python -m ima_lanes evaluate runs/single/best.pt data/tusimple-expanded data/tusimple-expanded/ima-test.jsonl runs/single/holdout.json --overlays runs/single/errors
python -m ima_lanes operating-point runs/single/best.pt data/tusimple-expanded data/tusimple-expanded/ima-val.jsonl data/tusimple-expanded/ima-test.jsonl runs/single/operating-point.json
~~~

Validation loss selects the saved weights. The separate cutoff diagnostic verifies both manifest digests before reading the holdout. Each decoded lane needs at least two present rows. A match requires at least half of the union of visible rows to coincide within 0.025 image widths. Maximum-cardinality bipartite matching produces pooled counts, precision, recall and F1. Ordered-slot mean absolute error uses all annotated rows independently of the cutoff. The common-grid score is distinct from native benchmark protocols.

## Inference and dispatch

~~~powershell
python -m ima_lanes predict runs/single/best.pt runs/single/predictions.json path/to/image.jpg --overlays runs/single/overlays
python -m ima_lanes advise 0.72 1.2
~~~

Pass ordered frames from one clip and `--dt 0.0333` to enable the temporal filter. Its fresh flag distinguishes measurements that updated the state from propagated estimates. The dispatch simulator consumes a support score and segment length. A structured JSON proposal uses exactly `speed_kmh` and `allow_lane_change`. The verifier preserves or tightens a scenario-specific envelope.

## Experimental evidence

| Observed holdout | Spatial F1 at 0.50 | Moment F1 at 0.50 | Validation-selected spatial / moment F1 |
| --- | ---: | ---: | ---: |
| TuSimple, 16-frame pilot | 0.000 | 0.064 | — |
| TuSimple, expanded | 0.011 | 0.017 | 0.011 / 0.024 |
| BDD100K pilot | 0.000 | 0.000 | 0.000 / 0.000 |

The first row averages three seeds on four fixed test frames. For expanded TuSimple, a 0.45 cutoff selected for the moment model added one matched lane and 19 false positives. The spatial cutoff and both BDD100K cutoffs stayed at 0.50. The observed BDD100K spatial decoder reduced ordered-slot error while emitting no eligible lane at that cutoff. These pilots do not establish improved lane matching or transfer to independent cameras and fog events.

![Common-grid test F1 and ordered-slot MAE on real-image pilots](figures/paired-decoder-results.png)

[Training and held-out records](results/spatial-studies) contain histories, configurations, manifest selection provenance, scores and checkpoint digests. The [cutoff records](results/operating-points) contain the validation grid and both holdout outcomes. Binary checkpoints are produced under `runs/<study>/<head>-<seed>/best.pt`. The digest records identify locally executed weights. [Controlled studies](results/controlled-checks.json) describe synthetic tracking and explicit proposal verification.

## Repository map

| Path | Contents |
| --- | --- |
| `ima_lanes/model.py`, `spatial.py` | Scattering inversion, encoder, scale fusion, spatial and moment heads, losses |
| `ima_lanes/data.py`, `annotations.py`, `config.py` | Native annotation conversion, sample and split checks, augmentation, configuration validation |
| `ima_lanes/experiment.py`, `metrics.py`, `operating.py` | Training, checkpointed inference, matching and validation-only operating-point selection |
| `ima_lanes/tracking.py`, `advisory.py` | Optional row filtering and finite offline planning |
| `ima_lanes/__main__.py` | Command-line interface |
| `scripts/`, `configs/` | Dataset preparation, paired experiments, figure generation and run settings |
| `results/`, `figures/`, `docs/`, `tests/` | Evidence, architecture, methodology and validation |

## Troubleshooting

- **Mirror unavailable or TLS error.** Try `--system-curl` or use local images and annotations with `convert`. The expanded TuSimple and BDD100K studies used the documented mirrored revisions.
- **Split audit rejects a path, group or decoded duplicate.** Correct the acquisition partition or annotation path at the source and rerun training with all three manifests.
- **Operating-point manifest mismatch.** Use the byte-identical validation and holdout manifests from training or start a fresh run with the intended partitions.
- **Too many supported lanes.** Check label semantics and the slot limit. `configs/bdd-standard.json` uses more slots for dense annotations.
- **Run directory already exists.** Choose a fresh run output. Existing checkpoints remain available for evaluation.
- **Zero matches.** Inspect overlays and counts. Low coordinate error cannot compensate for absent or fragmented support under the matcher.

## Limitations and future work

The accessible datasets support small CPU studies. Archive-scale and native-evaluator results, CULane and FoggyLane runs, and learned-scale calibration on independent multiweather clips remain open. The dispatcher has scenario-specific limits and illustrative costs. Operator studies and evaluation of any future natural-language interface require separate protocols.

## Citation

Cite the repository at the commit used and the dataset papers or benchmark resources that apply to the run. The companion manuscript is titled *Spatial attention and validation-selected lane detection for uncertainty-aware dispatch*. Cite IMA as a research code and experiment repository while the manuscript is under review.

~~~bibtex
@misc{ima_spatial_lane,
  title = {Spatial attention for lane detection and uncertainty-aware dispatch},
  year = {2026},
  howpublished = {Research software and experimental records},
  url = {https://github.com/mawaisashraf3/IMA}
}
~~~

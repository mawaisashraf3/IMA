# R3 extended training and diagnostics

Run each pair against the already prepared manifests. The two configuration files specify seed 42, 60 epochs, batches of eight, five warm-up epochs and epoch-level row metrics. Validation objective selects weights before any holdout evaluation. The warm-up starts at 20% of the configured rate, then hands off to cosine decay. Each fresh run saves training objective, learning rate, cumulative gradient updates, ordinary row accuracy and balanced row accuracy.

```powershell
python -m pip install -r requirements-figures.txt
foreach ($case in @('tusimple-expanded','bdd-pilot')) {
    python -m scripts.spatial_study "configs/r3-$case.json" "data/$case" "data/$case/ima-train.jsonl" "data/$case/ima-val.jsonl" "data/$case/ima-test.jsonl" "runs/r3-$case"
}
python -m scripts.r3_report
python -m scripts.r3_report --from-records
```

The final command regenerates every R3 plot from tracked measurements, without loading images or model weights. PNGs are 300 dpi for Word and the PDFs are vector originals for publication. The code does not redistribute dataset images. Checkpoints remain in local run directories and their SHA-256 digests are tracked with the diagnostics.

Equation (33) in R3 corresponds to the linear warm-up and cosine schedulers in `ima_lanes/experiment.py`. Row metrics are recorded after pooling all minibatch decisions at score cutoff 0.50. `ima_lanes/diagnostics.py` computes the held-out matrices, scale coverages and group-wise resampling using the checkpoint and manifest identities.

| Evidence | Files and interpretation |
| --- | --- |
| Learning curves | Training and validation loss, row balanced accuracy and selected validation epochs. Head objectives contain different terms. |
| Instance results | Common-grid TP, FP, FN, precision, recall and F1. Test stress simulates fog only for eligible records. |
| Row confusion | Annotated class by predicted class at cutoff 0.50. Percentages normalize over the annotated class. |
| Scale coverage | Fraction of annotated position errors no larger than 0.5, 1, 2 or 3 estimated scales, compared with the analytical Laplace reference. |
| Group resampling | 2,000 fixed-seed resamples of acquisition-group count triples. The 2.5th and 97.5th percentiles express variation across the available groups. They omit retraining variation and are unstable under sparse matching. |

The prior 14-epoch runs use different batch size and no warm-up. The comparison therefore studies a training protocol rather than isolating an epoch-count effect. TuSimple and BDD100K records cover benchmark subsets with distinct lane annotation conventions. See the [dataset register](dataset-status.md) for the CULane and FoggyLane acquisition status.

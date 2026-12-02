# R4 structured support and enlarged partitions

The detector predicts row positions, presence scores and conditional scales. The optional support layer chooses one contiguous interval of length at least two for each slot, or an empty prediction. It maximizes summed threshold-adjusted log odds, a conditional-scale term and a penalty for excessive adjacent displacement. The dynamic program below is the implemented solution.

- Start a length-two interval at the previous row or extend the best interval ending there.
- Retain the better terminal utility and associated start. Select the best positive terminal utility across endpoints. Retain an empty mask if all utilities are nonpositive.
- Select the threshold and scale weight using validation instance F1 and a fixed lexicographic rule. The same-cutoff independent mask separates threshold selection from the interval constraint.
- Apply the chosen mask at prediction, and use it as the optional tracker's measurement eligibility. The original coordinate and scale arrays remain intact. The profile is valid only for checkpoint bytes matching the saved digest.

The recurrence runs in linear time in the number of slots times rows. The continuity constraint always removes internal gaps. This property does not imply better agreement with reference annotations, and a gap may be evidence of occlusion. The controlled comparison records support sizes, gaps, instance counts and scores.

## Reproduction

Install the [base requirements](../requirements.txt) and [figure requirements](../requirements-figures.txt), then acquire the same annotated partitions:

~~~powershell
python -m scripts.prepare_tusimple_subset data/r4-tusimple --host https://hf-mirror.com --system-curl --counts 80 24 36
python -m scripts.prepare_bdd_subset data/r4-bdd --host https://hf-mirror.com --system-curl --counts 56 18 18
python -m scripts.r4_study tusimple --train
python -m scripts.r4_study bdd --train
~~~

For an existing release run, omit `--train` to regenerate its profile and diagnostics. Section 7.5 of R4 derives the utility and recurrence in Equations (34)–(35). The expanded configurations use 72 epochs and batches of 12. All checkpoint selection and profile fitting use validation. Results archives carry the dataset hashes, configuration, history, model digest and evaluation records. Earlier paired comparisons use the 60-epoch checkpoints produced by the [extended campaign](r3-experiments.md):

~~~powershell
New-Item -ItemType Directory -Force results/r4/structured
foreach ($case in @('tusimple-expanded','bdd-pilot')) {
    foreach ($head in @('spatial','moments')) {
        python -m ima_lanes structured-support "runs/r3-$case/$head-42/best.pt" "data/$case" "data/$case/ima-val.jsonl" "data/$case/ima-test.jsonl" "results/r4/structured/$case-$head.json"
    }
}
python -m scripts.r4_study figures
~~~

## Inference

~~~powershell
python -m ima_lanes predict runs/r4-tusimple/best.pt runs/r4-tusimple/lanes.json path/to/image.jpg --support-profile results/r4/expanded/tusimple/support.json --overlays runs/r4-tusimple/overlays
~~~

For track output, provide an ordered sequence from one clip and a verified frame interval via `--dt`. See the [dataset execution register](dataset-status.md) for the unexecuted CULane and FoggyLane conditions. The dispatch model remains an offline decision analysis with scenario-specific constraints.

## Expanded held-out results

All F1 scores use the common-grid matcher. The second and third F1 columns hold the validation-selected cutoff fixed.

| Dataset | Train / val / test | Updates | Best epoch | Fixed F1 | Selected cutoff F1 | Contiguous F1 | Same-cutoff / contiguous gaps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TuSimple | 80/24/36 | 504 | 17 | 0.0069 | 0.0069 | 0.0069 | 6 / 0 |
| BDD100K | 56/18/18 | 360 | 67 | 0.0000 | 0.0430 | 0.0421 | 37 / 0 |

Both selected profiles use a scale weight of zero. Contiguity removed internal row gaps on observed images, while the number of matched instances was unchanged at the same cutoff. The small number of matches limits generalization. The generated-fog comparisons reuse the observed test annotations.

- [Support comparisons, including generated fog](../figures/r4-support-comparison.pdf)
- [Objectives and row balanced accuracy for the expanded partitions](../figures/r4-expanded-learning.pdf)
- [Machine-readable run records](../results/r4/expanded)

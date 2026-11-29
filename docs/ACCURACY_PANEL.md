# Runpod CUDA accuracy and performance panel

`boltr eval` runs two single-chain predictions in separate processes, writes their outputs and logs, and produces `report.json`. Run the inference commands on the configured Runpod CUDA worker. Use a new output directory for each run. The workstation can rescore a downloaded report and its original output tree with Python 3.9 or later. The native runner needs the LibTorch-enabled binary, a supported exported checkpoint with its sibling manifest and hyperparameters, and validated reference chemistry.

```sh
boltr eval results/native --checkpoint /path/to/boltz2_conf.safetensors --extra-mols-dir /path/to/ccd-json
boltr eval results/reference --engine boltz --bolt-command /path/to/boltz --checkpoint /path/to/boltz2_conf.ckpt --cache-dir /path/to/boltz-cache
boltr eval results/native --score-existing
```

The panel contains chain A of KABLE2.5 and the human VAPB MSP domain. Both NMR entries were released in 2026. The embedded coordinates come from model 1, matched to the deposited sequence by mmCIF label sequence number. Only the sequence is passed to the predictor. Related structures may have been available during training. [9SMT](https://www.rcsb.org/structure/9SMT) · [9WGH](https://www.rcsb.org/structure/9WGH)

The GPU smoke panel uses CUDA, two host compute threads, seed 42, an empty MSA, one recycle, 12 diffusion steps, one sample, and step scale 1.5. Native runs use native preprocessing. Upstream runs use Boltz preprocessing. Compare revisions within the same engine on the same host with the same assets. Wall time covers process startup, preprocessing, loading, inference, and output. Peak RSS is the operating system's per-child high-water mark.

The Cα-lDDT score counts experimental Cα pairs less than 15 Å apart. Each pair earns one quarter point for each absolute distance error below 0.5, 1, 2, and 4 Å. Missing predicted coordinates earn zero for affected pairs. The score ranges from 0 to 1. The report includes reference pair counts, coordinate coverage, checkpoint and input hashes, and command lines. Failed cases retain their logs, timing, and memory measurements and have a null delivered score. When available, the native raw sample entries record their own coordinate hashes, Cα-lDDT and geometry QC outcomes before and after relaxation. The command returns a failure status if any case fails. [lDDT method](https://academic.oup.com/bioinformatics/article/29/21/2722/195896)

## CPU pilot on 2026-11-21

The pilot used an Intel Core i7-6700, Boltz 2.2.1, PyTorch 2.3.0+cu121, and PyTorch Lightning 2.5.0. The upstream CPU predictor used bfloat16 mixed precision. The source confidence checkpoint had SHA-256 `090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1`.

| Upstream case | Matched / reference Cα | Reference pairs | Cα-lDDT | Wall time (min) | Peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9SMT | 127 / 127 | 2,955 | 0.6033 | 67.0 | 4.74 |
| 9WGH | 128 / 128 | 2,560 | 0.3863 | 34.5 | 4.80 |

Recomputing the pair distances from both output PDBs with Gemmi and NumPy reproduced the reported scores exactly. Each timing is a single observation on a shared workstation. The Boltr build and test suite ran during part of the 9SMT prediction.

Native Boltr stopped at checkpoint validation for both cases. Its Pairformer parser rejected `use_trifast`. The checkpoint also enables four unsupported input-embedder features. All 5,102 exported weights matched the source tensors after dtype conversion. Both native runs produced a null score. [Native architecture validation](../boltr-backend-tch/src/architecture.rs)

### Isolated CPU measurements

- For one 512-token input with 128 pair channels and two threads, the relative-position encoder's peak process RSS fell from 982 MiB to 691 MiB. The numerical test compares the row-block projection with the dense one-hot projection. [Relative-position encoder](../boltr-backend-tch/src/boltz2/relative_position.rs)
- For a contiguous float32 tensor with 5,000 atoms, the old scalar export and the bulk copy returned identical XYZ values. Median coordinate extraction time was 40.8 ms and 0.0174 ms, respectively, over 25 alternating measurements per implementation after two warm-ups each. The test used one CPU thread and excluded file writing. [Coordinate export](../boltr-cli/src/predict_tch.rs)

The Runpod A40 build report includes the corresponding CUDA pilot and the three-recycle, 200-step comparison. Use `--profile production` to select those settings. [A40 build results](A40_BUILD_RESULTS.md)

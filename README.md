# Does voting over random colour legends improve segmentation?

An experiment measures whether voting over colour-legend permutations improves zero-shot street-scene segmentation.

**Write-up:** *Does voting over random colour legends improve segmentation?* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com). The full draft is in [draft.md](draft.md).

## Question

Does a per-pixel vote over independently permuted colour legends improve dataset-pooled mean intersection-over-union (mIoU) relative to individual segmentation passes?

## Setup

The run used the Open Vision Banana 4B zero-shot transformer with the FLUX.2 Klein Base 4B pipeline, on eight selected COCO panoptic val2017 images mapped to 13 street-scene classes. It used a Kaggle Tesla T4, float16 with CPU offload, 28 inference steps, and a 512-pixel short side (688 × 512 output). Seven passes used recorded seeds and different colour permutations per image. The settings and selection are described in [draft.md](draft.md), with versions and run metadata in [results/run_info.json](results/run_info.json).

Pixels are snapped to the nearest legend colour or black, then voted per pixel. mIoU pools confusion matrices across images, ignores ground-truth void, counts predicted void as a miss, and averages classes with nonzero union. The single-pass mean and standard deviation aggregate pass-level pooled scores.

## Results

The following values are rounded from [results/vote_curve.csv](results/vote_curve.csv):

| Method | Dataset-pooled mIoU |
|---|---:|
| Single-pass mean ± standard deviation | 0.6367 ± 0.0086 |
| First pass | 0.6398 |
| Vote over first 3 passes | 0.6677 |
| Vote over first 5 passes | 0.6699 |

![Dataset-pooled mIoU versus number of voted passes](results/vote_curve.png)

The single-pass mean and first-pass score are different aggregations. Per-image pass scores, seeds, and inference times are in [results/per_pass.csv](results/per_pass.csv).

## Reproduce

From a fresh clone, create an environment and install the dependencies (use a CUDA-compatible PyTorch installation for inference):

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The following CPU-only command redraws the chart from the committed summary table; it does not rebuild the table:

```sh
python plot_results.py
```

To rerun inference, obtain a licensed local copy of the COCO panoptic validation parquet in the schema used by the [dataset mirror](https://huggingface.co/datasets/nielsr/coco-panoptic-val2017), including embedded image and label bytes and segment metadata. Then run:

```sh
python select_images.py data_dl/p0.parquet data_sel
DATA_ROOT=data_sel OUT=output python run.py
```

Selection requires PyArrow and writes images, semantic labels and metadata locally. Inference requires a CUDA GPU, access to both model repositories and their weights, and potentially acceptance of their terms; model download and GPU use may incur costs. No paid API is used. The script pins the model revisions and writes fresh results under `output/`; its pilot timing determines the sample and pass count, so a new run may differ. To chart a new run, place its `vote_curve.csv` in a separate copy of `results/` before running the chart script. The committed aggregate table cannot be rebuilt from the available per-image mIoU values: per-pixel predictions and pooled confusion matrices were not retained.

## Repository layout

- `select_images.py` — select images and prepare semantic labels from the local parquet.
- `run.py` — run inference, voting and scoring.
- `plot_results.py` — redraw the summary chart.
- `results/` — committed scores, timings, metadata and chart.
- `draft.md` — experiment write-up.

## Licences

Code is MIT licensed; see [LICENSE](LICENSE). The [Open Vision Banana model card](https://huggingface.co/FunAILab/Open-Vision-Banana) states the FLUX Non-Commercial License for the released weights. The [FLUX.2 Klein Base 4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) states Apache-2.0 for the base model; the fine-tuned weights have their own terms. The [COCO panoptic mirror card](https://huggingface.co/datasets/nielsr/coco-panoptic-val2017) does not state a licence in the supplied write-up; image-level and annotation terms remain unverified. Model weights, source images and labels are not redistributed here.

## Caveats

This is a small, selected sample, not a random COCO sample or a Cityscapes replication. Seeds vary by image and pass, but there is no independent repeated run or uncertainty estimate across samples. The recorder did not calculate a seven-pass vote or the longer vote curves discussed in the draft. The aggregate scores cannot be independently reconstructed from the committed artifacts, and dataset rights need verification before sharing images or labels. GPU inference and data preparation have not been rerun as part of this review.

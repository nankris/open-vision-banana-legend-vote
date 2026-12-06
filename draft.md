<!--
Title options:
1. Legend voting helps a little, on eight street-scene images
2. Three legend passes captured most of the gain I could measure
3. A small check of colour-legend voting, not a Cityscapes replication
-->
# Does voting over random colour legends improve segmentation?

*Open Vision Banana 4B, seven legend-permuted passes on eight street-scene images, measured on a Kaggle Tesla T4.*

On my small sample, a three-pass majority vote raised official dataset-pooled mIoU from 0.6367 to 0.6677, and a five-pass vote reached 0.6699. Each pass took about 112.6 seconds on a T4, so the gain costs a lot of GPU time. The sample is eight COCO images and not Cityscapes, so treat this as a small check on the claim and not as a replication.

## The post that started this

A [post about Open Vision Banana](https://x.com/HuggingPapers/status/2121817605396664807) (117 likes and 8,887 impressions when I checked the post) and a [reported Cityscapes voting result](https://x.com/robotsdigest/status/2121653897790206050) of 75.7 mIoU with a 20-pass vote made me want a measurement of my own. The paper ([arXiv:2611.15844](https://arxiv.org/abs/2611.15844)) claims legend ensembling can add up to 8.7 mIoU on Cityscapes without retraining. Those figures are the authors', not mine, and they use a different dataset and a 20-pass vote.

## Setup

### Model and licence

I used the 4B zero-shot weight-averaged Open Vision Banana transformer (`FunAILab/Open-Vision-Banana`, subfolder `final_models/4B/zeroshot/checkpoint-87500-95000-w25/transformer`, revision `558ea8abe9818b2f72932f6a828cc28e58ccbc6b`) inside the [FLUX.2 Klein Base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) pipeline (revision `a3b4f4849157f664bdbc776fd7453c2783562f4d`), with diffusers 0.42.0. The [OVB model card](https://huggingface.co/FunAILab/Open-Vision-Banana) distributes the released weights under the FLUX Non-Commercial License. The underlying 4B base model is Apache-2.0. The fine-tuned transformer should not be assumed to inherit the base model's commercial permissions.

### Data

Cityscapes val is registration-gated, so I did not use it. The sample is eight COCO panoptic val2017 images mapped to 13 street-scene classes: road, sidewalk, building, fence, traffic light, vegetation, sky, person, car, bus, truck, bicycle, and motorcycle. Building includes both the building and house COCO categories. I favoured scenes with road, sky, and vehicles or people, so this is not a random COCO sample and it is not Cityscapes.

The [Hugging Face panoptic mirror card](https://huggingface.co/datasets/nielsr/coco-panoptic-val2017) I used to obtain the images does not state a licence. Image-level terms and the annotation licence were not independently verified for publication, so this repository does not redistribute the images or labels.

### Hardware and voting

Hardware was a Kaggle session with two Tesla T4s visible. The run used GPU 0 in float16, with `enable_model_cpu_offload`, 28 inference steps, and a 512-pixel short side (output size 688 × 512, both sides multiples of 16). PyTorch was 2.11.0+cu130, Transformers 5.20.2.

Each pass used a different random permutation of a fixed colour legend (and a recorded seed), then snapped generated pixels to the nearest legend colour or to black. Voting is per pixel, majority over the first k passes.

### Scoring

Official dataset mIoU is the mean of class intersection-over-union after pooling the confusion matrix over the evaluated images. Ground-truth pixels outside the 13 classes are ignored. A predicted void (black) on a labelled pixel counts as a false negative, and only classes with a nonzero union are averaged. The official single-pass mean and standard deviation come from the seven pass-level dataset-pooled mIoU values, not from averaging per-image scores first. Page times in `run_info.json` are per-pass inference only and exclude model load.

### Compute budget

A two-pass pilot on the first image took 105.60 s and 110.04 s (mean 107.82 s). With a 6,600-second inference budget, a 20-image, 20-pass run would not fit. The script therefore used the prepared fallback: the minimum of eight images and as many passes as the budget allowed, which was seven.

The official recorder only writes vote curves for k in {1, 3, 5, 10, 20} when those values do not exceed the pass count, so this run's official curve is k = 1, 3, and 5. All 56 planned passes finished. The logged kernel session ran about 108.5 minutes from the first to the last event, and 56 inference passes summed to 6,306.348 seconds.

## Results

Official dataset-pooled mIoU on 8 images:

| Method | mIoU |
|---|---:|
| Single-pass mean (7 passes, ±1 SD) | 0.6367 ± 0.0086 |
| Vote, first 1 pass | 0.6398 |
| Vote, first 3 passes | 0.6677 |
| Vote, first 5 passes | 0.6699 |

![Dataset-pooled mIoU versus number of voted passes](results/vote_curve.png)

A five-pass vote is 0.0332 above the official single-pass mean, and 0.0301 above the official one-pass vote. Almost all of that gain is already present at three passes (0.6677 at k = 3 against 0.6699 at k = 5). The one-pass vote (0.6398) is the dataset-pooled mIoU of pass 1 only, so it differs from the seven-pass single-pass mean (0.6367).

Mean time per pass was 112.613 seconds (median 108.959 s, min 105.597 s, max 131.355 s) over all 56 passes. That is about 9.4 minutes per image for seven legends, in float16 with CPU offload at 688 × 512. No pass raised an error, and no all-black output was recorded.

The official metric is not the mean of the per-image scores. The mean of the 56 per-image mIoU values is 0.4859, which is a different aggregation and is not the headline figure. Per-image means across the seven passes ranged from 0.4030 to 0.5770. Those per-image numbers are inspection only.

I did not compute a seven-pass vote. The existing recorder never writes k = 7, so there is no official mIoU for a vote over every pass that was run.

## What it means

This is not a Cityscapes number, and it is not a 20-pass vote, so it does not confirm or refute the 75.7 or +8.7 figures above.

- On this eight-image, 13-class sample, a majority vote improved official dataset-pooled mIoU by about three points over the single-pass mean, and almost all of that gain was already present at three passes.
- If you try this yourself, three passes captured nearly all of the gain here, though eight images cannot say whether that holds elsewhere.
- The cost is high on a T4: each pass takes well over a minute, so seven legends add up quickly.
- A 20-image, 20-pass run was not feasible in the planned budget at this speed, so the official curve stops at five voted passes.
- These results come from a small, selected COCO proxy, not Cityscapes, and they use a research-only, non-commercial fine-tuned transformer.

## Caveats and what I'd do next

Eight images is a small, biased sample. The class set is a coarse mapping from COCO panoptic categories, unlisted pixels are ignored, and predicted black is always a miss.

The released OVB weights are under the FLUX Non-Commercial License. The underlying 4B base model is Apache-2.0, and the fine-tuned transformer should not be assumed to inherit the base model's commercial permissions. I have not verified the COCO panoptic image or annotation terms for publication, so I am not redistributing those files.

Next I would like a 10- and 20-pass curve on a larger, less selected sample, and a clean licence path before showing example images.

## Reproduce

Official scores and the vote-curve chart are in [this repository](https://github.com/nankris/open-vision-banana-legend-vote) (`results/vote_curve.csv`, `results/per_pass.csv`, `results/run_info.json`, `results/vote_curve.png`). The images and labels are not. From a clone, `select_images.py` documents how the eight-image list and 13-class mapping were built, if you already have a licensed copy of COCO panoptic val2017. The curve can be redrawn with:

```bash
python plot_results.py
```

A T4 rerun uses the 4B OVB transformer in the FLUX.2 Klein Base 4B pipeline, float16, 28 steps, a 512-pixel short side, and the recorded seeds in `per_pass.csv`.

# Controlled Diagnosis of the Lab-to-Field Accuracy Drop in Few-Shot CLIP Adaptation for Plant Disease Classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24968883.svg)](https://doi.org/10.5281/zenodo.24968883)

Plant disease classifiers trained on laboratory images (PlantVillage) lose accuracy on field images.
This repository contains a controlled experiment that measures how much **background**, **lighting** and **scale** each
contribute to that drop for few-shot PD-Adapter (reimplemented from Zhang et al., 2026) on three CLIP backbones.

## Research questions and hypotheses

| | Question | Hypothesis | Outcome |
|---|---|---|---|
| **RQ1** (main) | How much do background, lighting and scale each change the top-1 accuracy of PD-Adapter on field images, and which factor matters most? | **H1** (exploratory): background produces the largest change | Supported |
| **RQ2** | Does the background effect persist against an area-matched random occlusion, and is it consistent across backbones, methods and datasets? | **H2** (confirmatory, decision rule fixed before results were inspected): the SAM background mask beats the area-matched random mask by at least 2 points | Supported |
| **RQ3** | How much does a field background reduce the accuracy of PlantVillage leaves pasted onto it, compared with a grey canvas? | **H3** (exploratory): field backgrounds give lower accuracy than the grey canvas | Supported |

## Data

| Role | Dataset | Notes |
|---|---|---|
| Source (laboratory) | PlantVillage (Hughes and Salathé, 2015), 38 classes, 54,305 images | `color` version |
| Target (field) | iBean, 3 classes | Makerere AI Lab, downloaded automatically from Hugging Face `AI-Lab-Makerere/beans` |
| Target (field) | Pumpkin Leaf Diseases Dataset From Bangladesh (Rashid et al., 2024), 5 classes | Mendeley Data, https://doi.org/10.17632/wtxcw8wpxb.1 |
| Target (field) | RoCoLe (Parraga-Alava et al., 2019), robusta coffee, 3 classes | labels from `Annotations/RoCoLe-classes.xlsx` |
| Annotations | 90 field leaf masks and 30 PlantVillage leaf masks | see [`annotations/`](annotations/README.md) |

The datasets are not included in this repository. The field evaluation uses 4,765 images (4,855 minus the 90 annotated images).
The notebooks expect the following layout:

```
data/
  plantvillage/color/                                          38 class subfolders
  pumpkin/Pumpkin Leaf Diseases Dataset From Bangladesh/       5 class subfolders
  rocole/RoCoLe A robusta coffee leaf images dataset/          including Annotations/RoCoLe-classes.xlsx
  bean/                                                        created automatically
annotations/
  field/bean, pumpkin, rocole/                                 90 masks
  plantvillage/                                                30 masks and manifest_30.csv
outputs/                                                       created automatically when the notebooks run
```

## Method in brief

- **Model.** PD-Adapter (r = 256, g = 64, dropout 0.2, loss 0.7 contrastive + 0.3 center, AdamW, 300 epochs, batch 128) on CLIP ViT-L/14, CLIP ViT-B/16 and BioCLIP, with 5 seeds and 16 training images per class.
- **Few-shot evaluation.** K = 1, 5, 10, 16 and N = 5, 8, 11, with 100 episodes per cell and 15 queries per class.
- **Image interventions.** SAM background mask (`facebook/sam-vit-base`, box prompt covering 5 to 95% of the frame), area-matched random mask, lighting normalisation (CLAHE, luminance), scale (70% centre crop, 70% shrink), checks F1 to F5 (dilated mask, coloured fill, blurred background, background only, crop to leaf) and a dose control at 25, 50 and 75%.
- **Reverse test (RQ3).** PlantVillage leaves pasted onto a grey canvas, a field background and a blurred field background at the same position and scale (1,888 pairs).
- **Statistics.** One-sided paired t-test over episodes with Holm correction across 12 cells for H2, repeated with an image-level bootstrap, and image-level bootstrap intervals for all other contrasts.
- **No data leakage.** The adapter is trained only on the PlantVillage training pool, tuning uses only PlantVillage validation images, and no field image is used for training or tuning (see `paper_figures/Fig1.png`).

## Repository structure

```
notebooks/
  1_main_experiment.ipynb          main experiment (H1, H2, H3, all contrasts)
  2_additional_experiments.ipynb   dose control, macro-F1, per-class recall
  3_hpo_sensitivity.ipynb          PD-Adapter tuning with Optuna as a sensitivity check
  4_iou_and_sensitivity.ipynb      IoU against the final annotations, 4,528-image sensitivity analysis, validation of the 30 PlantVillage masks
results/
  1_main/                          notebook 1 output (tables, figures, reproducibility files with the 5-seed adapters, episodes and data split)
  2_additional/                    notebook 2 output
  3_hpo/                           notebook 3 output
  4_iou_sensitivity/               notebook 4 output
error_analysis/
  failure_coding_sheet_vitl14.csv  55 failure cases with codes A, B, C, D and notes
  panel/                           visual panels per class, with every row labelled by its code
annotations/                       annotation rules and manual masks
paper_figures/
  make_paper_figures.py            creates Fig. 1 to Fig. 5 of the manuscript from the files in results/
  Fig1.png to Fig5.png             manuscript figures (600 dpi)
requirements.txt
```

## How to run

Run from the project folder or from `notebooks/`. Notebook 1 runs first. Notebooks 2, 3 and 4 only read the notebook 1 output
(`outputs/main_results/`) and can therefore run in parallel. Times were measured on 2 NVIDIA T4 GPUs.

| Notebook | Input | Hardware | Time |
|---|---|---|---|
| 1 | `data/` (Bean downloaded automatically), `annotations/field/` | GPU, internet to download models | 2.4 h |
| 2 | notebook 1 output, `data/`, `annotations/plantvillage/` | GPU | 0.3 h |
| 3 | notebook 1 output, `data/plantvillage/` | GPU | 1.3 h |
| 4 | notebook 1 output, `annotations/`, `data/plantvillage/` | CPU | a few minutes |

Every notebook also has a logic test on synthetic data that runs on a CPU in about a minute, for example
`SMOKE=1 jupyter nbconvert --to notebook --execute notebooks/1_main_experiment.ipynb`.

The files in `results/` come from a run with the initial annotations for notebooks 1 and 2, after which IoU and the validation of
the 30 PlantVillage masks were recomputed with the final annotations in notebook 4. For that reason `results/4_iou_sensitivity/`
supersedes `results/1_main/annotation_iou.csv` and `results/2_additional/pv30_mask_validation.csv`. The manual masks serve only
as the IoU reference and are never used for masking or for accuracy, so the annotation corrections leave all other results unchanged.
When notebooks 1 and 2 are run again with the annotations in this repository, they use the final annotations directly.

## Manuscript figures

All manuscript figures are created directly from the result files, without numbers typed by hand.

```
python paper_figures/make_paper_figures.py
```

| Figure | Content | Data source |
|---|---|---|
| Fig1.png | Experimental protocol and data separation | diagram |
| Fig2.png | Image variants for one image per dataset | `results/1_main/figures/variant_examples.png` |
| Fig3.png | Accuracy differences for all contrasts with 95% CI | `results/1_main/contrasts.csv` |
| Fig4.png | H2 per cell and per segmenter | `results/1_main/h2_decision_rule_all_backbones.csv`, `h2_per_segmenter.csv`, `results/4_iou_sensitivity/annotation_iou_v2.csv` |
| Fig5.png | Dose control | `results/2_additional/dose_control_summary.csv` |

The script only needs numpy, pandas, matplotlib and Pillow and runs on a CPU in a few seconds.

## Main results

**H1, background produces the largest change** (difference from the original image in points, mean over 12 cells):

| Backbone | Background (SAM mask minus original) | CLAHE | Shrink 70% | Luminance | Centre crop 70% |
|---|---|---|---|---|---|
| ViT-L/14 | −8.00 | −2.87 | −2.36 | −0.68 | −0.67 |
| ViT-B/16 | −8.99 | −4.65 | −3.67 | −1.34 | −0.58 |
| BioCLIP | −6.58 | −4.63 | −2.30 | −0.42 | +0.65 |

The ranking holds on the 4,528 images with a valid SAM mask (background −7.74, −8.68 and −6.50) and on Pumpkin, the dataset with the most accurate masks.

**H2, SAM mask vs area-matched random mask.** All 36 of 36 cells pass (12 per backbone), with mean differences of +11.63 (ViT-L/14), +12.76 (ViT-B/16) and +12.86 (BioCLIP).
The difference is positive in 15 of 15 method and backbone combinations, in 9 of 9 within-dataset combinations and in 9 of 9 dose-control comparisons (3 doses x 3 backbones).
All 36 cells also pass on the 4,528 valid-mask images and under the image-level bootstrap.

**H3, reverse test** (PD-Adapter, 1,888 pairs). Field background minus grey canvas is −27.06 (ViT-L/14), −27.98 (ViT-B/16) and −17.09 (BioCLIP).

**Segmentation quality** (final annotations, single-main-leaf rule). SAM IoU is 0.617 on Bean, 0.914 on Pumpkin and 0.747 on RoCoLe, and the 30 PlantVillage leaf masks reach a mean IoU of 0.750 and a leaf recall of 0.966.
The advantage of masking over the random mask grows with segmentation accuracy, from at most +4.90 points with colour-based segmenters to +8.47 to +15.72 points with GrabCut and SAM.

**Tuning (sensitivity check).** Tuning learning rate, weight decay and τ on PlantVillage validation data raises PlantVillage accuracy but not field accuracy, while H2 still passes 36 of 36 cells and all contrasts keep their direction. The main results use the default configuration.

## Error analysis

The 55 images that are correct on the original but wrong after masking (ViT-L/14, K = 5, N = 11, wrong in at least 4 of 5 seeds) were coded visually as
A wrong object (16), B cuts the leaf or lesions (10), C failed mask (9) and D correct mask (20). Cross-dataset predictions occur far more often
with a wrong mask (A and B, 15 of 26) than with a correct mask (D, 2 of 20), so mask errors bias the H2 contrast towards zero.

Code definitions. **A** the mask lies mostly outside the main leaf, so the main leaf is removed. **B** the mask is on the main leaf but cuts part of
the leaf or its lesions. **C** the mask covers less than 5% or more than 95% of the frame and counts as failed. **D** the mask fits the main leaf.
Every row in `error_analysis/panel/` is labelled with its code so that the coding can be checked independently.

## Column and key names in result files

Result files keep the column names and keys written by the original run, so several of them are short Indonesian labels.
Inside the code and these files, the hypothesis comparing the SAM mask with the random mask is labelled H1 for historical reasons,
and it corresponds to H2 in the manuscript and in this README. The most frequent labels are listed below.

| Label | Meaning | Label | Meaning |
|---|---|---|---|
| `selisih` | difference (points) | `lulus` | passed the decision rule |
| `asli` | original image | `acak`, `kontrol acak` | random mask control |
| `masker` | mask | `latar` | background |
| `kontras` | contrast | `sel` | K x N cell |
| `gambar` | image | `kelas` | class |
| `sakit`, `sehat` | diseased, healthy | `dosis` | dose |
| `tutup latar`, `tutup bebas` | background covered, free positions covered | `kandidat` | candidate segmenter |
| `bawaan` | default configuration | `rata` | mean |
| `jumlah` | count | `tidak konklusif` | inconclusive |
| `cahaya`, `skala` | lighting, scale | `arah balik` | reverse test |
| `kabur` | blurred | `abu` | grey canvas |
| `lapangan` | field | `hijau` | greenness |

## Limitations

- This is a reimplementation rather than a reproduction, and the class descriptions of the original paper are not released, which lowers PlantVillage accuracy (86.76 vs 94.26 on ViT-L/14). All conclusions rest on paired differences within one implementation.
- H1 and H3 were formulated after the first results and are exploratory, while the H2 decision rule was fixed in advance.
- SAM masks can select the wrong object or cut the leaf, and only failed masks (area below 5% or above 95%) can be filtered automatically.
- Bean is inconclusive because its SAM IoU is below 0.70, mainly because SAM often captures several leaflets of the compound bean leaf.
- The reverse test uses field backgrounds obtained with SAM masks, so wrong-object errors may carry over.
- The error analysis was coded by one rater on ViT-L/14 only.

## Citation and license

The repository is archived on Zenodo. The DOI https://doi.org/10.5281/zenodo.24968883 covers all versions and always resolves to the latest one, and the first release (v1.0.0) is https://doi.org/10.5281/zenodo.24968884.
The repository is released under the MIT License (see `LICENSE`).

## References

- Zhang, J., Chen, X., Yang, Y., Liu, Y., Yin, Z. and Huang, Z. (2026). Lightweight adaptation of CLIP for few-shot plant disease recognition. Multimedia Systems, 32(3), 238. https://doi.org/10.1007/s00530-026-02298-7
- Hughes, D. P. and Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. arXiv:1511.08060. https://doi.org/10.48550/arXiv.1511.08060
- Makerere AI Lab (2020). iBean: Bean disease dataset. https://huggingface.co/datasets/AI-Lab-Makerere/beans
- Rashid, M. R. A., Biswas, J. and Hossain, M. M. (2024). Pumpkin Leaf Diseases Dataset From Bangladesh. Mendeley Data, V1. https://doi.org/10.17632/wtxcw8wpxb.1
- Parraga-Alava, J., Cusme, K., Loor, A. and Santander, E. (2019). RoCoLe: A robusta coffee leaf images dataset for evaluation of machine learning based methods in plant diseases recognition. Data in Brief, 25, 104414. https://doi.org/10.1016/j.dib.2019.104414
- Stevens, S. et al. (2024). BioCLIP: A vision foundation model for the tree of life. CVPR 2024, 19412–19424. https://doi.org/10.1109/CVPR52733.2024.01836
- Kirillov, A. et al. (2023). Segment Anything. ICCV 2023, 3992–4003. https://doi.org/10.1109/ICCV51070.2023.00371

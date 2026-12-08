# Leaf mask annotations

The manual masks serve **only as a reference** for judging the quality of the automatic masks (IoU). They are never used to
mask backgrounds, train models or compute accuracy.

| Folder | Content | Used in |
|---|---|---|
| `field/bean/`, `field/pumpkin/`, `field/rocole/` | 90 field leaf masks (30 per dataset, drawn at random per dataset with seed 99) | notebook 1 and notebook 4 Part A |
| `plantvillage/` | 30 PlantVillage leaf masks and `manifest_30.csv` (image list) | notebook 2 and notebook 4 Part C |

File format: black and white PNG (white = leaf, black = background) with the same size as the original image, named `<index>.png`.
The indices of the 90 field images are listed in `results/1_main/reproducibility/annot_index.json`.

## Annotation rules

The target is **a single main leaf**, chosen in this order of priority.

1. The leaf held directly in the hand (fingers touching the blade, not the petiole).
2. Otherwise, the leaf closest to the image centre.
3. If two leaves are equally close, the larger one.

| Situation | Mask |
|---|---|
| Lesions, rust, discolouration, brown or dry tissue still attached | White |
| Holes inside the leaf surrounded by leaf tissue | White (consistent with hole filling in the SAM masks) |
| Bites or tears at the leaf edge | Follow the actual edge, with the missing part black |
| Parts of the target leaf hidden by another leaf or a finger | Black, with only the visible part white |
| Other leaflets of the same compound leaf (Bean) | Black |
| Petioles, fingers, other leaves, fallen leaves on the ground | Black |

All masks were drawn and checked manually in GIMP (Pencil Tool, no antialiasing).

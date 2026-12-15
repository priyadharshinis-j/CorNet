# CorNet: Correspondence-Centric Graph Learning for Copy-Move Forgery Localization and Source–Target Disambiguation

Official code for the paper *"CorNet: Correspondence-Centric Graph Learning for Copy-Move Forgery Localization and
Source–Target Disambiguation"* (Priyadharshini S and Prakash P, submitted to *Expert Systems with Applications*).

CorNet treats candidate matches, rather than pixels or patches, as the units of reasoning. Self-correlation
proposes the top-K matches of every image cell; each match becomes a node of a correspondence graph whose edges
encode the geometric compatibility of displacements. A compatibility-weighted graph attention network refines the
nodes, a pair head and a direction head score every correspondence, and a fusion decoder produces separate
**source** and **target** masks.

## Results (final model, thresholds fixed on validation data)

| Test set | Pixel F1 | Source F1 | Target F1 | Distinguished | Image F1 | AUC |
|---|---|---|---|---|---|---|
| BESTI test (1,000) | 0.904 | 0.882 | 0.958 | 990 | – | – |
| CASIA-CMFD (1,311) | 0.588 | 0.462 | 0.488 | 878 | 0.872 | 0.917 |
| CoMoFoD (200) | 0.400 | 0.236 | 0.292 | 81 | 0.734 | 0.796 |
| COVERAGE (100) | 0.469 | 0.356 | 0.420 | 63 | 0.739 | 0.818 |

Pixel scores are per-image averages over the forged images. "Distinguished": predicted source and target each
overlap the ground truth by more than 50 pixels. CASIA-CMFD, CoMoFoD and COVERAGE are evaluated without any
fine-tuning, and no threshold is chosen on a test set.

## Files

| File | Purpose |
|---|---|
| `cornet_v4_model.py` | Model, losses, data loaders and the on-the-fly copy-move generator |
| `cornet_v4_single.py` | Training (50 epochs) with checkpoint and threshold selection on validation data |
| `cornet_eval.py` | Shared evaluation helpers (datasets, metrics, figures) |
| `cornet_v4_eval.py` | Final test on BESTI, CoMoFoD, CASIA-CMFD and COVERAGE |
| `cornet_v4_robust.py` | Robustness test on the 24 post-processing conditions of CoMoFoD |
| `cornet_v4_ablation.py` | Ablation study (variants A0–A4 and a repeated run A0b), BESTI test |
| `cornet_v4_ablation_real.py` | Ablation variants evaluated on CoMoFoD and CASIA-CMFD |
| `cornet_v4_qualitative.py` | Qualitative figures |
| `cornet_v4_graphs.py` | Training curves and analysis plots |
| `cornet_v4_complexity.py` | Parameters, FLOPs, inference time and memory |
| `figures/cornet_fig_algorithms.py` | Diagrams of the graph construction and pair–direction stages |
| `run_v4_autorestart.bat`, `run_v4_ablation_autorestart.bat` | Windows launchers that resume after an interruption |

## Installation

```
conda create -n cornet python=3.11
conda activate cornet
pip install -r requirements.txt
```
The ResNet-50 ImageNet weights are downloaded by torchvision on first use.

## Data

The scripts expect the following folders (edit the path constants at the top of the scripts if your layout differs:
`DATA` in `cornet_v4_model.py`, `GRIP_ROOT` in `cornet_v4_single.py`, `CASIA_ROOT` and `COVERAGE_ROOT` in
`cornet_eval.py`, and the `CKPT` / `OUT_DIR` / `ROOT` run folders):

```
C:\cornet\data\
    BESTI\train\  (incl. COCO_CMF_systhetic_train_dataset.csv)   BESTI\test\  (incl. test.csv)
    train2014\           MS COCO 2014 training images (source photos for generated forgeries and authentic negatives)
    CoMoFoD_small_v2\    CoMoFoD (512 x 512 version, all post-processed variants)
    CASIA-CMFD\          copy-move subset of CASIA v2.0 with source/target masks
    COVERAGE\            image\, mask\, label\TFlabel.mat
    Grip\                GRIP dataset (validation only)
```
All datasets are publicly available from their original authors; they are not redistributed here.

## Usage

```
python -u cornet_v4_single.py          # train (about 4.3 days on one 12 GB GPU); writes runs\cornet_v4\cornet_best.pt
python -u cornet_v4_eval.py            # final test on the four test sets
python -u cornet_v4_robust.py          # robustness on CoMoFoD
python -u cornet_v4_ablation.py        # ablation (about 10 h per variant)
python -u cornet_v4_ablation_real.py   # ablation variants on CoMoFoD and CASIA-CMFD
python -u cornet_v4_qualitative.py     # qualitative figures
python -u cornet_v4_graphs.py          # training curves and analysis plots
python -u cornet_v4_complexity.py      # model complexity
```
Training and the ablation resume from the last checkpoint if they are interrupted.

## Trained model

The trained weights (`cornet_best.pt`, with its pixel and image thresholds) are available at:https://github.com/priyadharshinis-j/CorNet/releases/tag/V1.0.

## Citation

If this code is useful in your work, please cite the paper (reference to be added after publication).

## License

MIT License (see `LICENSE`).

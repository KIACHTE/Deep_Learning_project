# Head Proportion Check

A Blender add-on that checks if a sculpted 3D head has natural proportions. It uses a PointNet trained on generated heads.
Deep Learning course project, 2026.

Video: https://youtu.be/4fxcAwehIEE

![The add-on in Blender](images/addon.png)

## Reproduce the results

```
pip install -r requirements.txt
python training/reproduce.py
```

This runs the trained models on the 600 test heads. MB-Lab and the full dataset are not needed.

| Method (error in SD, lower is better) | All | Natural | Mistakes |
|---|---|---|---|
| Always the average | 1.13 | 0.77 | 1.37 |
| Classical shape fit | 0.67 | 0.38 | 0.86 |
| PointNet, points only | 0.47 | 0.29 | 0.60 |
| PointNet, points + surface direction | **0.41** | 0.26 | 0.50 |

The classical numbers are read from `classical.npz`, made by `classical.py`.

## Install the add-on

1. Zip the folder `addon/head_check`.
2. In Blender (4.2 or newer, used with 5.3): Edit > Preferences > Get Extensions > arrow menu > Install from Disk, and choose the zip.
3. In the 3D View press N, open the **Head Check** tab, choose a head and click **Check head**.

Pink sticks out, blue is sunk in.

## Dataset

12,000 training, 600 validation and 600 test heads, made with MB-Lab. About 60% have added sculpting mistakes. The labels are 15 measurements calculated from each mesh.

![Example heads](images/dataset_samples.png)

The full file is about 490 MB, so only the test set is here (`training/test_data.npz`). To make all of it again, install [MB-Lab](https://github.com/animate1978/MB-Lab) in Blender, check the path `D` in `measure.py`, and run in the `training` folder:

```
python make_data.py data.npz 12000 600 600
```

## Train again

Run in the `training` folder, after making the dataset:

```
python train.py run_nrm 12 1 12000 3     # with surface direction, about 30 minutes on a CPU
python train.py run_xyz 12 0 12000 3     # points only
python recal.py run_nrm 3 --save
python recal.py run_xyz 3 --save
python classical.py
python evaluate.py
python figures.py
python export_addon.py run_nrm           # puts the model into the add-on
```

`export_mblab.py`, `vis.py` and `ssm.py` made the `.npz` template files that are already here.

## Limits

The test heads are generated, not real scans. The tool is for realistic adult heads. Ears are not checked.

## Licence

AGPL-3.0, because the data comes from MB-Lab.

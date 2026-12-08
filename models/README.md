# Model weights

Get the combined detector checkpoints from the project maintainer and save them here.

| File | Source |
| --- | --- |
| `main_best.pt` | `main_fast/weights/best.pt` from the Colab YOLOv8n run on `merged`. It detects the three crops' ripeness stages and `chili_defect`. |
| `defect_best.pt` | `defect_v2/weights/best.pt` from the Colab YOLOv8s run on `merged_defect`. Its sole class is `defect`, used to flag possible damage. |
| `mobile_sam.pt` | Optional Ultralytics MobileSAM checkpoint for polygon outlines. [Official download instructions](https://docs.ultralytics.com/models/mobile-sam/#model-download) |

## Live camera checkpoint

Save the trained `best.pt` from Colab here as `v1_best.pt`. Use `v2_best.pt`
for the next version and follow the same pattern for later runs.

`current.pt` is a copy of the active weights. The copy works on Windows without
the permissions needed to create symlinks.

Run this command from the project root to activate version 1.

```powershell
python ml/scripts/set_current.py v1
```

The phone-photo evaluation script uses `models/current.pt` by default.

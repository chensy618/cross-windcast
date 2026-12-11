# cross-windcast (WindCast v2)

Regional-only, terrain-conditioned, cross-resolution downscaling of 10 m wind over Northern Norway.
MEPS + AROME-Arctic (2.5 km) in, u10 / v10 out at any resolution; trained on MET Nordic v4 (1 km),
verified against Frost stations.

```
forecasts ─► lifting ─► fusion ◄─ terrain + time
          ─► backbone ─► decoder (any grid / window / points) ─► head ─► u10, v10
```

| Stage | Options (`configs/base.yaml`) |
|---|---|
| 1 Lifting | `crop`, `linear` |
| 2 Latent | grid size, width, modes |
| 3 Fusion | `concat`, `add`, `gating`, `attention` |
| 4–5 Backbone | `identity`, `resnet`, `unet`, `fno`, `ufno`, `uno`; depth, residual |
| 6 Decoder | `crop`, `interp`, `gno` |
| 7 Objective | `direct`, `residual` |
| 8 Supervision | grid, station fine-tuning, joint |

## Usage

```bash
sbatch slurm/build_data.slurm --start 2025-04-01 --end 2026-11-30   # 1 km target + terrain
sbatch slurm/smoke.slurm                                            # tests + GPU check
python -m crosswind.train --config configs/base.yaml
python -m crosswind.evaluate --run <run_dir> --split val
python scripts/launch_stage.py configs/stages/stage1_lifting.yaml --submit
```

Write each stage's winner (chosen on validation data) into `configs/selected.yaml`. Tests:
`python -m pytest -q tests`.

## Notes

- The domain is the v1 regional window cut to 298 × 344 cells (745 × 860 km), so 5 / 2.5 / 1 /
  0.5 / 0.1 km are all whole grids.
- The 1 km MET Nordic target starts in 2025-04 and covers 83 % of the domain (masked).
- Below 1 km only consistency can be measured, not accuracy.

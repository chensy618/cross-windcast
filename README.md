# cross-windcast (WindCast v2)

Regional-only, terrain-conditioned, cross-resolution downscaling of the 10 m wind over Northern
Norway. MEPS and AROME-Arctic (2.5 km) in, u10 / v10 out at any requested resolution. The model
is trained on MET Nordic v4 at 1 km and verified independently against Frost stations. The
global branch of WindCast v1 is removed (ablation: −0.01 m/s).

```
MEPS + AROME-Arctic (4 fields each, 2.5 km) ─► lifting ─► z ┐
terrain (28 descriptors, 1 km) + time ──► auxiliary encoder ─► a ┴► fusion ─► backbone
     ─► decoder (any grid / window / points) ─► pointwise head ─► u10, v10
```

| Plan component | Code | Options (`configs/base.yaml`) |
|---|---|---|
| Domain, grids, resampling | `crosswind/grid.py` | `DOMAIN`, `Grid.at_resolution`, `window`, `sample` |
| CROP spectral core | `crosswind/models/spectral.py` | `analyze` / `synthesize` / `SpectralWeights` |
| 1 Spectral lifting | `crosswind/models/lifting.py` | `model.lifting.kind`: `crop` \| `linear` |
| 2 Latent representation | `crosswind/models/model.py` | `model.latent`, `model.width`, `*.modes` |
| 3 Feature fusion | `crosswind/models/fusion.py` | `model.fusion.kind`: `concat` \| `add` \| `gating` \| `attention` |
| Auxiliary encoder | `crosswind/models/aux_encoder.py` | `model.aux`, `data.terrain_fields` |
| 4–5 Intermediate network | `crosswind/models/backbones.py` | `model.backbone.name`: `identity` \| `resnet` \| `unet` \| `fno` \| `ufno` \| `uno`; `depth`, `residual` |
| 6 Projection / decoder | `crosswind/models/decoders.py` | `model.decoder.kind`: `crop` \| `interp` \| `gno` |
| Pointwise head | `crosswind/models/model.py` | `model.head` (`extras`: `base`, `terrain`) |
| 7 Learning objective | `crosswind/training/runner.py` | `objective`: `direct` \| `residual` |
| 8 Supervision | `crosswind/training/runner.py` | `train.station_weight`, `train.grid_weight`, `train.init_from`, `data.holdout_groups` |
| Data | `crosswind/data/` | `data.*` |
| Training | `crosswind/train.py` | `train.*` |
| Evaluation, resolution transfer | `crosswind/evaluate.py` | `eval.*` |

## How the cross-resolution part works

- **One rectangle, many resolutions.** `DOMAIN` is the v1 regional window: x −411.25 … 448.75 km,
  y −341.25 … 403.75 km on the windcast LAEA plane, 745 × 860 km. Every resolution of the plan
  (5, 2.5, 1, 0.5, 0.1 km) is a whole number of cells, so all grids share the rectangle exactly.
  The 299 × 345 v1 cache is cut to 298 × 344 (its last row and column are dropped).
- **Spectral representation.** `analyze` treats a field on any grid as a truncated Fourier series
  of its mirror extension, with no jump at the non-periodic edges. It uses forward-normalised
  FFTs with a cell-centre phase correction. A band-limited field gives the same coefficients
  from any resolution, to float precision (`tests/test_spectral.py`).
- **Query anywhere.** `synthesize` evaluates the series at the cells of any grid or window, or at
  scattered points. CROP lifting therefore accepts inputs at any resolution, and CROP projection
  outputs any resolution, a sub-km window, or the stations directly.
- **Fixed latent grid.** The backbone always works on the fixed latent grid (default ≈ 5 km,
  149 × 172), whatever the input or output resolution.

## Data

| | Source | Coverage |
|---|---|---|
| Inputs | v1 cache `cache/multimodel_2024-03-01_2026-11-14_lam{.npz,_grid.npy}`: MEPS + AROME-Arctic, 10u 10v 2t msl | 2024-03 – 2026-11, 00 / 12 UTC, leads 0–66 h every 6 h |
| Target | MET Nordic v4 u10 / v10, v1 `metnordic_st` (717 × 752 native cells), regridded by `scripts/build_target.py` | 2025-04 – 2026-11, 6-hourly; covers 83 % of DOMAIN (west and east edge strips masked) |
| Terrain | v1 `static/terrain_descriptors_1km_norway.npz` (28 descriptors), interpolated by `scripts/build_terrain.py` | whole domain, 1 km |
| Stations | Frost observations in the input cache (99 stations), 5 k-means spatial groups | hourly |

Outputs are written under `/cluster/work/projects/nn8106k/siyan/cross-windcast/`
(`target/`, `static/`, `stats/`, `runs/`, `logs/`).

## Running

```bash
sbatch slurm/build_data.slurm --start 2025-04-01 --end 2026-11-30   # terrain + 1 km target (CPU)
sbatch slurm/smoke.slurm                                            # tests + a few GPU batches of the baseline

# one run (GPU env: /cluster/projects/nn8106k/siyan/envs/wfno-arm312)
python -m crosswind.train --config configs/base.yaml
python -m crosswind.evaluate --run /cluster/work/projects/nn8106k/siyan/cross-windcast/runs/baseline/seed0 --split val

# the optimisation stages, one component at a time on top of configs/selected.yaml
python scripts/launch_stage.py configs/stages/stage1_lifting.yaml            # print the runs
python scripts/launch_stage.py configs/stages/stage1_lifting.yaml --submit   # sbatch them
```

After each stage, write the winning overrides into `configs/selected.yaml`. Choose the winner
on the validation split only; `slurm/train.slurm` evaluates on `val` unless `EVAL_SPLIT=test`.
Each run directory holds `config.yaml`, `history.json`, `best.pt`, `summary.json` (parameters,
peak GPU memory, time per epoch) and `eval_<split>.json`. `eval_<split>.json` holds:

- `grid_1km`: model, MEPS, AROME-Arctic and their mean vs MET Nordic.
- `stations`: training groups vs held-out groups.
- `transfer`: per resolution, vs MET Nordic and vs the 1 km prediction, compared on the coarser
  of the two grids by area mean.
- Decoding time per resolution.

Tests: `python -m pytest -q tests` (CPU is enough).

## Open design points (to settle in the stages)

- **Band limit vs. detail.** With 48 retained modes on the mirror period, the shortest resolved
  wavelength is about 36 km (x) and 31 km (y). The plan's baseline (direct objective, no head
  extras) cannot output detail finer than that, which is coarser than its own 2.5 km input.
  Two mechanisms carry finer detail:
  - the residual objective (stage 7), which adds the 2.5 km input mean back;
  - head extras (`model.head.extras: [base, terrain]`), which bring terrain at the query
    resolution.

  Head extras make the output depend on the query resolution: the smoke test showed ≈ 0.2–0.4
  m/s between 5 km and 1 km, against ≈ 0 for pure CROP. `evaluate.py` reports that consistency
  for every run.
- **Parameters.** Full spectral weights dominate: lifting 2.4 M and terrain lifting 4.1 M of
  6.9 M (v1: 0.15 M). `factorization: depthwise` (a per-channel spectral filter + 1 × 1 mixing)
  is the cheap alternative.
- **Target period.** The 1 km MET Nordic window over the whole domain starts in 2025-04, so the
  default splits are train 2025-04 – 2026-02, val 2026-03 – 05, test 2026-06 – 11. Test has no
  winter. Downloading `metnordic_st` back to 2024-03 (v1 `download_metnordic.py --window
  stations`) would allow a seasonal split. The masked strips (83 % coverage) would need a wider
  window.
- **Sub-km.** MET Nordic is a 1 km model-derived reference, so below 1 km `evaluate.py` measures
  consistency only. Head-extra terrain below 1 km comes from interpolated 1 km descriptors until
  descriptors are recomputed from the DTM (v1 `static/dtm50`, `terrain_fine_r200m.zarr`).

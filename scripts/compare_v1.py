"""Compare a v2 run with WindCast v1 at the Frost stations, on exactly the same samples.

    python scripts/compare_v1.py --run OUT_ROOT/runs/baseline/seed0 [--split test]

Samples: the (init, lead) pairs of the v2 split (default test) where the v2 prediction, the
observation, every v1 model (all seeds) and every baseline are present. The v1 extended period
tests 2026-04-01..2026-11-14, so the v2 val (2026-08/09) and test (2026-10-01..11-14) splits
both lie inside it.

v1 models (extended period, Norwegian stations, 5 spatial folds x 3 seeds): each pred.npz holds
the residual against the four-model mean (IFS, AIFS, MEPS, AROME-Arctic) for its held-out group
only; the five folds of a seed are merged, so every station is predicted by a model that has
not seen it. Scores are averaged over the seeds (mean +- std).

Station sets:
  v2_holdout  the v2 held-out groups (data.holdout_groups): unseen by v2 and by v1
  v2_train    the other stations: seen by v2 in training, unseen by v1 (not a fair comparison)
  all         all 99 stations
Note the inputs differ: v1 uses IFS + AIFS + MEPS + AROME-Arctic, v2 only MEPS + AROME-Arctic.

Metrics: vector RMSE (m/s), its change against the IFS + AIFS mean (the v1 convention, %) and
against the four-model mean, RMSE where the observed speed >= high_wind, speed bias; vector
RMSE per lead. Writes <run>/compare_v1_<split>.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswind.config import checkpoint_path  # noqa: E402
from crosswind.data.dataset import WindDataset  # noqa: E402
from crosswind.train import build  # noqa: E402

V1 = Path("/cluster/work/projects/nn8106k/siyan/windcast")
PERIOD = "2024-03-01_2026-11-14"
V1_MODELS = {   # name: (runs directory, run name pattern, residual base: 'own' = base in pred.npz, 'mix')
    "v1 point-wise MLP": (f"runs_a1_{PERIOD}", "point_terrain_g{g}_s{s}_mix_lr1e-05", "mix"),
    "v1 SFNO+MLP": (f"runs_a1_{PERIOD}", "sfno_terrain_g{g}_s{s}_mix_lr1e-05", "mix"),
    "v1 dual GNO": (f"runs_dual_{PERIOD}",
                    "dual_sfno-fno_g{g}_s{s}_rg60_rr10_phys-all_r16m8x16_g16m8x16_z0_head-mlp_lr1e-05", "own"),
}
SEEDS, GROUPS = (0, 1, 2), range(5)


def load_v1(name, base_mix, station_ids):
    rdir, pat, base_kind = V1_MODELS[name]
    out = []
    for s in SEEDS:
        wind = None
        for g in GROUPS:
            p = np.load(V1 / rdir / pat.format(g=g, s=s) / "pred.npz", allow_pickle=True)
            assert (p["station"].astype(str) == station_ids).all(), "station order differs"
            base = p["base"] if base_kind == "own" else base_mix
            w = base + p["test"]
            if wind is None:
                wind = np.full_like(w, np.nan)
            sel = p["groups"] == g
            wind[:, :, sel] = w[:, :, sel]
        out.append(wind.astype(np.float32))
    return out                                                                # seeds x (N, L, S, 2)


def scores(pred, obs, m, high):
    e2 = ((pred - obs) ** 2).sum(-1)                                          # (N, L, S)
    sp_o, sp_p = np.hypot(*np.moveaxis(obs, -1, 0)), np.hypot(*np.moveaxis(pred, -1, 0))
    h = m & (sp_o >= high)
    return {"rmse_vec": float(np.sqrt(e2[m].mean())), "rmse_high": float(np.sqrt(e2[h].mean())) if h.any() else None,
            "bias_speed": float((sp_p - sp_o)[m].mean()), "n": int(m.sum()), "n_high": int(h.sum()),
            "rmse_by_lead": [float(np.sqrt(e2[:, li][m[:, li]].mean())) if m[:, li].any() else None
                             for li in range(m.shape[1])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    run = Path(args.run)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint_path(run), map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    src, stats, _, model, runner = build(cfg, device, splits=())
    model.load_state_dict(ck["model"])
    model.eval()
    R, st = src.regional, src.stations
    assert R.leads == [0, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66], "v1 predictions use all 12 leads"

    # v1 inputs and the baselines at the stations (the caches v1 trained on)
    lam = np.load(V1 / "cache" / f"multimodel_{PERIOD}_lam.npz", allow_pickle=True)
    ecm = np.load(V1 / "cache" / f"multimodel_{PERIOD}.npz", allow_pickle=True)
    mix = np.load(V1 / "cache" / f"multimodel_{PERIOD}_mix.npz", allow_pickle=True)
    for c in (ecm, mix):
        assert (pd.DatetimeIndex(c["inits"]) == R.inits).all(), "init times differ between caches"
    ids = st.ids
    fc = {str(k): lam["st_fc"][:, :, i] for i, k in enumerate(lam["models"])}
    fc |= {str(k): ecm["st_fc"][:, :, i] for i, k in enumerate(ecm["models"])}
    base_mix = mix["st_fc"].mean(2)
    baselines = {"MEPS": fc["meps"], "AROME-Arctic": fc["arome_arctic"],
                 "MEPS+AROME mean": (fc["meps"] + fc["arome_arctic"]) / 2,
                 "IFS+AIFS mean": (fc["ifs"] + fc["aifs"]) / 2, "four-model mean": base_mix}
    v1 = {k: load_v1(k, base_mix, ids) for k in V1_MODELS}

    # observations at the valid times, (N, L, S, 2)
    ti = st.time.get_indexer(R.inits)
    obs = np.stack([st.obs[np.clip(ti + ld, 0, len(st.time) - 1)] for ld in R.leads], 1)
    obs[(ti < 0) | (ti + max(R.leads) >= len(st.time))] = np.nan

    # v2 at the stations
    ds = WindDataset(src, args.split, stats)
    v2 = np.full_like(obs, np.nan)
    st_xy = torch.from_numpy(st.xy).to(device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=cfg["train"]["amp"] == "bf16"):
        for b in DataLoader(ds, batch_size=args.batch_size, num_workers=4):
            n, li = b["n"].numpy(), b["li"].numpy()
            p = runner.predict(runner.to_device(b), st_xy).float().cpu().numpy()   # (B, 2, S)
            v2[n, li] = p.transpose(0, 2, 1)

    preds = {"v2 " + cfg["name"]: [v2], **{k: [v] for k, v in baselines.items()}, **v1}
    ok = np.isfinite(obs).all(-1)
    for ps in preds.values():
        for p in ps:
            ok &= np.isfinite(p).all(-1)
    hold = np.isin(st.groups, cfg["data"].get("holdout_groups", []))
    sets = {"v2_holdout": hold, "v2_train": ~hold, "all": np.ones_like(hold)}
    high = cfg["eval"]["high_wind_ms"]
    res = {"run": str(run), "split": args.split, "holdout_groups": cfg["data"].get("holdout_groups", []),
           "inits": [str(R.inits[ok.any((1, 2))].min()), str(R.inits[ok.any((1, 2))].max())], "sets": {}}
    for sname, sel in sets.items():
        m = ok & sel[None, None]
        if not m.any():
            continue
        out = {}
        for k, ps in preds.items():
            sc = [scores(p, obs, m, high) for p in ps]
            r = {key: (float(np.mean([s[key] for s in sc])) if sc[0][key] is not None else None)
                 for key in ("rmse_vec", "rmse_high", "bias_speed")}
            r["rmse_vec_std"] = float(np.std([s["rmse_vec"] for s in sc]))
            r["n"], r["n_high"], r["n_seeds"] = sc[0]["n"], sc[0]["n_high"], len(sc)
            r["rmse_by_lead"] = list(np.mean([s["rmse_by_lead"] for s in sc], 0).astype(float)) \
                if all(v is not None for v in sc[0]["rmse_by_lead"]) else sc[0]["rmse_by_lead"]
            out[k] = r
        for k, r in out.items():
            r["vs_ifs_aifs_pct"] = 100 * (r["rmse_vec"] / out["IFS+AIFS mean"]["rmse_vec"] - 1)
            r["vs_four_model_pct"] = 100 * (r["rmse_vec"] / out["four-model mean"]["rmse_vec"] - 1)
        res["sets"][sname] = {"n_stations": int(sel.sum()), "scores": out}

    (run / f"compare_v1_{args.split}.json").write_text(json.dumps(res, indent=1))
    print(f"{args.split}: inits {res['inits'][0]} .. {res['inits'][1]}, v2 held-out groups {res['holdout_groups']}")
    for sname, d in res["sets"].items():
        print(f"\n[{sname}] {d['n_stations']} stations, {next(iter(d['scores'].values()))['n']} station samples")
        print(f"{'model':24s} {'rmse_vec':>14s} {'vs IFS+AIFS':>12s} {'vs 4-model':>11s} {'rmse_high':>10s} {'bias':>7s}")
        for k, r in d["scores"].items():
            sd = f"+-{r['rmse_vec_std']:.3f}" if r["n_seeds"] > 1 else ""
            hi = f"{r['rmse_high']:.3f}" if r["rmse_high"] is not None else "-"
            print(f"{k:24s} {r['rmse_vec']:7.3f}{sd:>7s} {r['vs_ifs_aifs_pct']:+11.1f}% {r['vs_four_model_pct']:+10.1f}% "
                  f"{hi:>10s} {r['bias_speed']:+7.2f}")
    print(f"\nwrote {run / f'compare_v1_{args.split}.json'}")


if __name__ == "__main__":
    main()

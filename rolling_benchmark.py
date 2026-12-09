"""
Rolling-origin (walk-forward) benchmark of Chronos-2 against classical baselines
on weekly antenna-sector traffic.

At every forecast origin t (one of the last N weeks of the data), each model sees
only the weeks up to and including t, and forecasts t+1 ... t+H. Nothing after t
is used: gaps in the history are interpolated *inside the context only*, and the
error scale used for MASE is computed on data before the first origin.

Models
  - naive           : value of the last observed week
  - seasonal_naive  : value 52 weeks before the target week
  - arima           : ARIMA(1,1,1) refit per sector and per origin (statsmodels)
  - chronos2        : Chronos-2 zero-shot, median forecast (autogluon/chronos-2-small)

Outputs (in --out, default results/)
  forecasts.csv     one row per (model, sector, origin, horizon)
  summary.csv       RMSE / MAE / MASE per model and horizon
  dm_tests.csv      Diebold-Mariano tests: Chronos-2 vs each baseline
  summary.md        the same tables in Markdown, ready for the README
  rolling_rmse.png  cross-sector RMSE per origin, h=1

Usage
  python rolling_benchmark.py                  # full run (needs chronos-forecasting)
  python rolling_benchmark.py --skip-chronos   # baselines only
  python rolling_benchmark.py --n-origins 52 --horizons 1 4
"""

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

MONTHS = {
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10,
    "novembre": 11, "décembre": 12, "decembre": 12,
}
FREQ = "7D"
SEASON = 52


# ----------------------------------------------------------------------------- data
def parse_french_date(s):
    parts = str(s).split()
    if len(parts) < 4 or parts[2].lower() not in MONTHS:
        return pd.NaT
    return pd.Timestamp(int(parts[3]), MONTHS[parts[2].lower()], int(parts[1]))


def load_panel(path):
    """Return a wide DataFrame: index = weekly dates on a regular grid, columns = sectors.
    Missing weeks stay NaN here; they are filled per origin, from the past only."""
    with open(path, "r", encoding="latin1") as f:
        header = next(i for i, line in enumerate(f) if "secteur" in line.lower())
    df = pd.read_csv(path, sep=";", encoding="latin1", skiprows=header)
    df.columns = [c.strip() for c in df.columns]
    df = df[["secteur", "tstamp", "trafic_mbps"]]
    df["date"] = df["tstamp"].map(parse_french_date)
    df["trafic_mbps"] = pd.to_numeric(df["trafic_mbps"], errors="coerce")
    df = df.dropna(subset=["date", "trafic_mbps"]).drop_duplicates(["secteur", "date"])
    wide = df.pivot(index="date", columns="secteur", values="trafic_mbps").sort_index()
    grid = pd.date_range(wide.index.min(), wide.index.max(), freq=FREQ)
    return wide.reindex(grid)


def context_upto(wide, origin_pos):
    """History up to and including the origin, with gaps filled from the past only:
    interior gaps are linearly interpolated between two observed past weeks, and
    a missing origin week is carried forward from the last observed week."""
    ctx = wide.iloc[: origin_pos + 1]
    return ctx.interpolate(limit_area="inside").ffill()


# --------------------------------------------------------------------------- models
def forecast_naive(ctx, horizons, _wide, _origin_pos):
    last = ctx.iloc[-1]
    return {h: last for h in horizons}


def forecast_seasonal_naive(ctx, horizons, _wide, _origin_pos):
    out = {}
    for h in horizons:
        lag = SEASON - h  # value observed 52 weeks before the target week
        out[h] = ctx.iloc[-1 - lag] if len(ctx) > lag else ctx.iloc[-1]
    return out


def make_arima_forecaster(failures):
    from statsmodels.tsa.arima.model import ARIMA

    def forecast_arima(ctx, horizons, _wide, _origin_pos):
        hmax = max(horizons)
        out = {h: {} for h in horizons}
        for sec in ctx.columns:
            y = ctx[sec].dropna().to_numpy()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fc = ARIMA(y, order=(1, 1, 1)).fit().forecast(hmax)
            except Exception:
                failures.append(sec)
                fc = np.repeat(y[-1], hmax)
            for h in horizons:
                out[h][sec] = fc[h - 1]
        return {h: pd.Series(v) for h, v in out.items()}

    return forecast_arima


def make_chronos_forecaster(model_id, device):
    import torch
    from chronos import Chronos2Pipeline

    pipe = Chronos2Pipeline.from_pretrained(model_id, device_map=device, torch_dtype=torch.float32)

    def forecast_chronos(ctx, horizons, _wide, _origin_pos):
        hmax = max(horizons)
        long = (
            ctx.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="secteur", value_name="trafic_mbps")
            .dropna(subset=["trafic_mbps"])  # drops weeks before a sector starts
        )
        # Only id, timestamp and target are passed: any other column would be
        # treated by Chronos-2 as a covariate.
        fc = pipe.predict_df(
            long[["secteur", "date", "trafic_mbps"]],
            prediction_length=hmax,
            id_column="secteur",
            timestamp_column="date",
            target="trafic_mbps",
            quantile_levels=[0.5],
        )
        fc = fc.sort_values(["secteur", "date"])
        fc["step"] = fc.groupby("secteur").cumcount() + 1
        return {h: fc[fc["step"] == h].set_index("secteur")["0.5"] for h in horizons}

    return forecast_chronos


# ------------------------------------------------------------------------ evaluation
def mase_scales(wide, first_origin_pos):
    """Mean absolute one-week change of each sector, measured before the test period."""
    pre = wide.iloc[: first_origin_pos + 1].interpolate(limit_area="inside")
    return pre.diff().abs().mean()


def diebold_mariano(d, h):
    """DM test on a loss-differential series d (one value per origin), with a
    Newey-West variance using h-1 lags and the Harvey et al. small-sample correction."""
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    gamma = [np.dot(dc[k:], dc[: n - k]) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return dbar, np.nan, np.nan
    dm = dbar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(dm), df=n - 1)
    return dbar, dm, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="histo_trafic.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n-origins", type=int, default=52, help="number of rolling forecast origins")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--min-history", type=int, default=SEASON + 4, help="weeks a sector needs before an origin")
    ap.add_argument("--model-id", default="autogluon/chronos-2-small")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-chronos", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    wide = load_panel(args.data)
    horizons = sorted(set(args.horizons))
    n_weeks = len(wide)
    # The last origin is the second-to-last week, so the final week is scored at h=1;
    # longer horizons are scored only where the target week exists.
    origins = list(range(n_weeks - 1 - args.n_origins, n_weeks - 1))
    print(f"{wide.shape[1]} sectors, {n_weeks} weeks "
          f"({wide.index[0].date()} to {wide.index[-1].date()}); "
          f"{len(origins)} origins from {wide.index[origins[0]].date()} to {wide.index[origins[-1]].date()}, "
          f"horizons {horizons}")

    arima_failures = []
    models = {
        "naive": forecast_naive,
        "seasonal_naive": forecast_seasonal_naive,
        "arima": make_arima_forecaster(arima_failures),
    }
    if not args.skip_chronos:
        print(f"Loading {args.model_id} ...")
        models["chronos2"] = make_chronos_forecaster(args.model_id, args.device)

    rows = []
    timings = {m: 0.0 for m in models}
    for k, pos in enumerate(origins):
        ctx = context_upto(wide, pos)
        observed = wide.iloc[: pos + 1].notna().sum()
        eligible = observed[observed >= args.min_history].index
        ctx = ctx[eligible]
        for name, fn in models.items():
            t0 = time.perf_counter()
            preds = fn(ctx, horizons, wide, pos)
            timings[name] += time.perf_counter() - t0
            for h in horizons:
                if pos + h >= n_weeks:
                    continue
                actual = wide.iloc[pos + h][eligible]
                for sec in eligible:
                    if pd.isna(actual[sec]) or sec not in preds[h].index:
                        continue  # no observed value for that week: nothing to score
                    rows.append((name, sec, wide.index[pos], wide.index[pos + h], h,
                                 float(actual[sec]), float(preds[h][sec])))
        if k % 10 == 0 or k == len(origins) - 1:
            print(f"  origin {k + 1}/{len(origins)} ({wide.index[pos].date()})")

    fc = pd.DataFrame(rows, columns=["model", "secteur", "origin", "target_date", "horizon", "actual", "predicted"])
    fc["error"] = fc["predicted"] - fc["actual"]
    scale = mase_scales(wide, origins[0])
    fc["scaled_abs_error"] = fc["error"].abs() / fc["secteur"].map(scale)
    fc.to_csv(os.path.join(args.out, "forecasts.csv"), index=False)

    # Score every model on exactly the same (sector, origin, horizon) points.
    key = ["secteur", "origin", "horizon"]
    common = fc.groupby(key)["model"].nunique()
    common = common[common == len(models)].index
    fc = fc.set_index(key).loc[common].reset_index()

    summary = (
        fc.groupby(["horizon", "model"])
        .agg(n=("error", "size"),
             RMSE=("error", lambda e: np.sqrt(np.mean(e ** 2))),
             MAE=("error", lambda e: np.mean(np.abs(e))),
             MASE=("scaled_abs_error", "mean"))
        .reset_index()
    )
    naive_rmse = summary[summary.model == "naive"].set_index("horizon")["RMSE"]
    summary["RMSE_vs_naive"] = summary["RMSE"] / summary["horizon"].map(naive_rmse)
    summary = summary.sort_values(["horizon", "RMSE"])
    summary.to_csv(os.path.join(args.out, "summary.csv"), index=False)

    # Diebold-Mariano: squared-error differential averaged across sectors at each origin.
    ref = "chronos2" if "chronos2" in models else "arima"
    sq = fc.assign(se=fc["error"] ** 2).pivot_table(index=["horizon", "origin"], columns="model", values="se")
    dm_rows = []
    for h in sorted(fc["horizon"].unique()):
        block = sq.loc[h]
        for other in models:
            if other == ref:
                continue
            dbar, dm, p = diebold_mariano(block[ref] - block[other], h)
            dm_rows.append((h, ref, other, dbar, dm, p))
    dm_df = pd.DataFrame(dm_rows, columns=["horizon", "model", "vs", "mean_loss_diff", "DM_stat", "p_value"])
    dm_df.to_csv(os.path.join(args.out, "dm_tests.csv"), index=False)

    # Markdown report
    with open(os.path.join(args.out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(f"Rolling-origin evaluation: {len(origins)} weekly origins "
                f"({wide.index[origins[0]].date()} to {wide.index[origins[-1]].date()}), "
                f"{fc['secteur'].nunique()} sectors, expanding window, no look-ahead.\n\n")
        f.write(summary.round(3).to_markdown(index=False))
        f.write(f"\n\nDiebold-Mariano tests (squared error, negative = {ref} better):\n\n")
        f.write(dm_df.round(4).to_markdown(index=False))
        f.write("\n")
    print("\n" + summary.round(3).to_string(index=False))
    print("\n" + dm_df.round(4).to_string(index=False))
    if arima_failures:
        print(f"\nARIMA fell back to naive {len(arima_failures)} times")
    print("Seconds per model: " + ", ".join(f"{m} {t:.0f}" for m, t in timings.items()))

    # Plot: cross-sector RMSE per origin at the shortest horizon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h0 = int(fc["horizon"].min())
    per_origin = (fc[fc.horizon == h0].groupby(["target_date", "model"])["error"]
                  .apply(lambda e: np.sqrt(np.mean(e ** 2))).unstack())
    ax = per_origin.plot(figsize=(10, 4.5), marker="o", ms=3, lw=1.2)
    ax.set_title(f"Cross-sector RMSE per target week, horizon {h0} week(s)")
    ax.set_xlabel("target week")
    ax.set_ylabel("RMSE (Mbps)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "rolling_rmse.png"), dpi=150)
    print(f"Results written to {args.out}/")


if __name__ == "__main__":
    main()

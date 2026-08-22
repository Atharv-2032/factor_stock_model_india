import sys
import os
import datetime
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import spearmanr

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.factors  import build_factor_table
from src.evaluate import compute_rank_ic, backtest, compute_performance, apply_transaction_costs

FEATURES = [
    "momentum_6m", "momentum_3m", "reversal",
    "volatility", "size", "price_to_high", "mean_reversion"
]

ROLLING_WINDOW_YEARS = 5   # train on most recent 5 years only
RETRAIN_FREQUENCY    = 1   # retrain every N months


def get_model():
    return lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=5,
        random_state=42,
        verbose=-1
    )


def rolling_walk_forward(df, rolling_years=5):
    """
    Walk-forward with rolling training window.

    Instead of expanding window (train on all history):
      train on 2005-2008 → predict 2009
      train on 2005-2009 → predict 2010

    Use rolling window (train on most recent N years only):
      train on 2006-2008 → predict 2009
      train on 2007-2009 → predict 2010
      train on 2008-2010 → predict 2011
      ...always most recent 5 years

    This ensures the model always reflects current market behavior
    rather than being anchored to patterns from 15+ years ago.
    """
    all_months  = sorted(df["date"].unique())
    start_idx   = rolling_years * 12
    test_months = all_months[start_idx:]

    print(f"total months available:   {len(all_months)}")
    print(f"rolling window:           {rolling_years} years")
    print(f"first prediction month:   {test_months[0].strftime('%Y-%m')}")
    print(f"last prediction month:    {test_months[-1].strftime('%Y-%m')}")
    print(f"total prediction months:  {len(test_months)}")
    print(f"\nrunning rolling walk-forward...")

    all_predictions = []

    for i, test_month in enumerate(test_months):
        # rolling window: only use most recent rolling_years of data
        window_start = pd.Timestamp(test_month) - pd.DateOffset(years=rolling_years)

        train_data = df[
            (df["date"] >= window_start) &
            (df["date"] <  test_month)
        ]
        test_data = df[df["date"] == test_month]

        if len(test_data) == 0 or len(train_data) < 100:
            continue

        X_train = train_data[FEATURES]
        y_train = train_data["target"]
        X_test  = test_data[FEATURES]

        model   = get_model()
        model.fit(X_train, y_train)

        preds   = model.predict(X_test)
        result  = test_data[["date", "ticker", "target"]].copy()
        result["predicted"] = preds
        all_predictions.append(result)

        if (i + 1) % 12 == 0:
            print(f"  completed {i + 1}/{len(test_months)} months "
                  f"— up to {test_month.strftime('%Y-%m')} "
                  f"(trained on {train_data['date'].min().strftime('%Y-%m')} "
                  f"to {train_data['date'].max().strftime('%Y-%m')})")

    predictions = pd.concat(all_predictions, ignore_index=True)
    print(f"\nrolling walk-forward complete")
    print(f"total predictions: {len(predictions)}")
    return predictions


def compare_expanding_vs_rolling(expanding_preds, rolling_preds):
    """
    Compare IC between expanding window (original) and rolling window (new).
    Shows which approach generalizes better to recent data.
    """
    print("\n" + "=" * 60)
    print("EXPANDING WINDOW vs ROLLING WINDOW COMPARISON")
    print("=" * 60)

    def get_monthly_ic(preds):
        monthly_ic = []
        for date, group in preds.groupby("date"):
            if len(group) < 5:
                continue
            ic, _ = spearmanr(group["predicted"], group["target"])
            if not np.isnan(ic):
                monthly_ic.append({"date": date, "ic": ic})
        return pd.DataFrame(monthly_ic)

    exp_ic   = get_monthly_ic(expanding_preds)
    roll_ic  = get_monthly_ic(rolling_preds)

    # overall comparison
    print(f"\noverall (full period):")
    print(f"  expanding window IC: {exp_ic['ic'].mean():.4f}")
    print(f"  rolling window IC:   {roll_ic['ic'].mean():.4f}")

    # recent period comparison (2020 onwards)
    exp_recent  = exp_ic[exp_ic["date"] >= "2020-01-01"]
    roll_recent = roll_ic[roll_ic["date"] >= "2020-01-01"]

    print(f"\nrecent period (2020 onwards):")
    print(f"  expanding window IC: {exp_recent['ic'].mean():.4f}")
    print(f"  rolling window IC:   {roll_recent['ic'].mean():.4f}")

    # year by year
    print(f"\nyearly IC comparison:")
    print(f"  {'year':<6} {'expanding':>12} {'rolling':>12} {'winner':>10}")
    print(f"  {'-'*44}")

    all_years = sorted(exp_ic["date"].dt.year.unique())
    for year in all_years:
        exp_year  = exp_ic[exp_ic["date"].dt.year == year]["ic"].mean()
        roll_year = roll_ic[roll_ic["date"].dt.year == year]["ic"].mean()
        winner    = "rolling" if roll_year > exp_year else "expanding"
        print(f"  {year:<6} {exp_year:>12.4f} {roll_year:>12.4f} {winner:>10}")

    return exp_ic, roll_ic


if __name__ == "__main__":

    # load combined factor table (historical + live)
    print("loading factor table...")

    # load historical factors
    hist_factors = pd.read_csv(
        "features/factors.csv", parse_dates=["date"]
    )
    print(f"historical factors: {hist_factors.shape}")

    # load live predictions to get live factor scores
    live_preds = pd.read_csv(
        "outputs/live_predictions.csv", parse_dates=["date"]
    )
    print(f"live predictions: {live_preds.shape}")

    # combine historical and live factor data
    # live_preds has the factor scores for 2024-2025
    common_cols = ["date", "ticker", "target"] + FEATURES
    hist_subset = hist_factors[common_cols].copy()
    live_subset = live_preds[common_cols].copy()

    # only keep live rows not already in historical
    hist_end    = hist_subset["date"].max()
    live_new    = live_subset[live_subset["date"] > hist_end]

    combined_factors = pd.concat(
        [hist_subset, live_new], ignore_index=True
    )
    combined_factors = combined_factors.dropna()

    print(f"combined factors: {combined_factors.shape}")
    print(f"date range: {combined_factors['date'].min().date()} "
          f"to {combined_factors['date'].max().date()}")

    # run rolling walk-forward on full combined dataset
    print("\n" + "=" * 60)
    print("ROLLING WALK-FORWARD (5-year window)")
    print("=" * 60)

    rolling_predictions = rolling_walk_forward(
        combined_factors,
        rolling_years=ROLLING_WINDOW_YEARS
    )

    rolling_predictions.to_csv(
        "outputs/rolling_predictions.csv", index=False
    )

    # evaluate rolling predictions
    print("\n" + "=" * 60)
    print("ROLLING WINDOW EVALUATION")
    print("=" * 60)

    monthly_ic = compute_rank_ic(rolling_predictions)
    returns_df = backtest(rolling_predictions, top_pct=0.10)
    returns_df = apply_transaction_costs(
        returns_df, rolling_predictions, cost_per_trade=0.002
    )

    print("\n--- ROLLING GROSS PERFORMANCE ---")
    compute_performance(returns_df, net=False)

    print("\n--- ROLLING NET PERFORMANCE ---")
    compute_performance(returns_df, net=True)

    # compare against expanding window
    print("\n" + "=" * 60)
    print("COMPARISON: EXPANDING vs ROLLING WINDOW")
    print("=" * 60)

    # load original expanding window predictions
    expanding_predictions = pd.read_csv(
        "outputs/predictions.csv", parse_dates=["date"]
    )

    # add live predictions to expanding for fair comparison
    exp_live    = live_preds[["date", "ticker", "target", "predicted"]].copy()
    exp_live_new = exp_live[exp_live["date"] > expanding_predictions["date"].max()]

    expanding_full = pd.concat(
        [expanding_predictions, exp_live_new], ignore_index=True
    )

    compare_expanding_vs_rolling(expanding_full, rolling_predictions)

    # focus specifically on 2024-2025 live period
    print("\n" + "=" * 60)
    print("LIVE PERIOD ONLY (2024-2025)")
    print("=" * 60)

    rolling_live = rolling_predictions[
        rolling_predictions["date"] >= "2024-01-01"
    ]

    if len(rolling_live) > 0:
        live_ic = compute_rank_ic(rolling_live)

        live_returns = backtest(rolling_live, top_pct=0.10)
        live_returns = apply_transaction_costs(
            live_returns, rolling_live, cost_per_trade=0.002
        )

        print("\n--- ROLLING LIVE GROSS PERFORMANCE ---")
        compute_performance(live_returns, net=False)

        print("\n--- ROLLING LIVE NET PERFORMANCE ---")
        compute_performance(live_returns, net=True)
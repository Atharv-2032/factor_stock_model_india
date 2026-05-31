import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data         import load_prices
from src.factors      import build_factor_table
from src.model        import walk_forward, save_predictions, load_predictions
from src.evaluate     import compute_rank_ic, backtest, compute_performance, apply_transaction_costs
from src.constituents import (download_nse_rebalancing_history,
                               build_membership_table,
                               save_membership_table,
                               load_membership_table)
import pandas as pd
import datetime

REBUILD_DATA        = False
REBUILD_FACTORS     = False
REBUILD_MEMBERSHIP  = False
REBUILD_PREDS       = True    # set True to rerun with survivorship fix

if __name__ == "__main__":

    print("=" * 50)
    print("step 1: prices")
    print("=" * 50)
    prices  = load_prices()
    tickers = prices.columns.tolist()

    print("\n" + "=" * 50)
    print("step 2: factors")
    print("=" * 50)
    if REBUILD_FACTORS or not os.path.exists("features/factors.csv"):
        factor_table = build_factor_table(prices)
        factor_table.to_csv("features/factors.csv", index=False)
    else:
        factor_table = pd.read_csv("features/factors.csv", parse_dates=["date"])
        print(f"loaded factor table: {factor_table.shape}")

    print("\n" + "=" * 50)
    print("step 3: membership table (survivorship bias fix)")
    print("=" * 50)
    if REBUILD_MEMBERSHIP or not os.path.exists("data/membership.csv"):
        rebalancing_df = download_nse_rebalancing_history()
        membership     = build_membership_table(
            current_tickers = tickers,
            rebalancing_df  = rebalancing_df,
            start_date      = datetime.date(2005, 1, 1),
            end_date        = datetime.date(2024, 1, 1)
        )
        save_membership_table(membership)
    else:
        membership = load_membership_table()

    print("\n" + "=" * 50)
    print("step 4: walk-forward validation")
    print("=" * 50)
    if REBUILD_PREDS or not os.path.exists("outputs/predictions.csv"):
        predictions = walk_forward(
            factor_table,
            train_years=3,
            membership=membership
        )
        save_predictions(predictions)
    else:
        predictions = load_predictions()

    print("\n" + "=" * 50)
    print("step 5: evaluation")
    print("=" * 50)
    monthly_ic = compute_rank_ic(predictions)
    returns_df = backtest(predictions, top_pct=0.10)
    returns_df = apply_transaction_costs(
        returns_df, predictions, cost_per_trade=0.002
    )

    print("\n--- GROSS PERFORMANCE ---")
    metrics_gross = compute_performance(returns_df, net=False)

    print("\n--- NET PERFORMANCE (after transaction costs) ---")
    metrics_net = compute_performance(returns_df, net=True)
import sys
import os
import datetime
import pandas as pd
import numpy as np
import lightgbm as lgb
from scipy.stats import spearmanr

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.auth     import get_kite
from src.data     import (download_all_prices, clean_prices,
                           get_instrument_tokens, get_nifty500_tickers)
from src.factors  import (get_monthly_prices, compute_momentum_6m,
                           compute_momentum_3m, compute_reversal,
                           compute_volatility, compute_size,
                           compute_price_to_high, compute_mean_reversion,
                           cross_sectional_normalize, compute_target,
                           build_factor_table)
from src.evaluate import compute_rank_ic, backtest, compute_performance, apply_transaction_costs

FEATURES = [
    "momentum_6m", "momentum_3m", "reversal",
    "volatility", "size", "price_to_high", "mean_reversion"
]

LIVE_START  = datetime.date(2024, 1, 1)
LIVE_END    = datetime.date(2025, 5, 31)


# ─── STEP 1: DOWNLOAD LIVE DATA ───────────────────────────────────────────────

def download_live_prices(kite, tickers, token_map):
    """
    Download ONLY Jan 2024 - May 2025 prices.
    Explicitly bounded to live period only.
    """
    print(f"\ndownloading live prices: {LIVE_START} to {LIVE_END}")

    all_series = []
    failed     = []

    for i, ticker in enumerate(tickers):
        token = token_map.get(ticker)
        if not token:
            failed.append(ticker)
            continue

        from src.data import download_single_stock
        series = download_single_stock(
            kite       = kite,
            ticker     = ticker,
            token      = token,
            start_date = LIVE_START,
            end_date   = LIVE_END
        )

        if series is not None and len(series) > 10:
            all_series.append(series)
        else:
            failed.append(ticker)

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(tickers)} done")

    if not all_series:
        raise ValueError("no live price data downloaded")

    prices = pd.concat(all_series, axis=1, sort=True)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    prices = prices[~prices.index.duplicated(keep="last")]

    # verify date range
    print(f"live prices date range: {prices.index[0].date()} to {prices.index[-1].date()}")
    print(f"live prices shape: {prices.shape}")

    # double check — should only have dates from 2024 onwards
    pre_2024 = prices[prices.index < "2024-01-01"]
    if len(pre_2024) > 0:
        print(f"warning: {len(pre_2024)} rows before 2024 — dropping them")
        prices = prices[prices.index >= "2024-01-01"]

    prices = prices.ffill().bfill()
    return prices


def load_live_prices():
    prices = pd.read_csv("data/prices_live.csv", index_col=0, parse_dates=True)
    print(f"loaded live prices: {prices.shape}")
    return prices


# ─── STEP 2: BUILD COMBINED PRICE SERIES ──────────────────────────────────────

def build_combined_prices(historical_prices, live_prices):
    """
    Combine historical and live prices correctly.
    Live prices already contain full history from Zerodha cache —
    we just need to extend historical with the new months.
    """
    # align to common tickers
    common_tickers = historical_prices.columns.intersection(live_prices.columns)
    print(f"common tickers in both periods: {len(common_tickers)}")

    hist = historical_prices[common_tickers].copy()
    live = live_prices[common_tickers].copy()

    # ensure both have datetime index
    hist.index = pd.to_datetime(hist.index)
    live.index = pd.to_datetime(live.index)

    print(f"historical rows: {len(hist)}")
    print(f"live rows before filter: {len(live)}")

    # keep only genuinely new dates from live
    # anything after the last date in historical
    hist_end   = hist.index.max()
    live_new   = live[live.index > hist_end]

    print(f"new rows from live (after {hist_end.date()}): {len(live_new)}")

    if len(live_new) == 0:
        print("warning: no new dates in live data beyond historical")
        print("         check that live data was downloaded correctly")
        return hist

    combined = pd.concat([hist, live_new])
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    print(f"combined price series: {combined.shape}")
    print(f"  historical: {hist.index[0].date()} to {hist.index[-1].date()}")
    print(f"  new live:   {live_new.index[0].date()} to {live_new.index[-1].date()}")

    return combined
# ─── STEP 3: TRAIN MODEL ON FULL HISTORICAL DATA ──────────────────────────────

def train_final_model(factor_table):
    """
    Train one model on all historical data (2005-2023).
    This is the model we use for live predictions.
    No walk-forward here — we use everything available.
    """
    print("\ntraining final model on full historical data...")

    # use all data up to end of 2023
    train = factor_table[factor_table["date"] < "2024-01-01"]

    X_train = train[FEATURES]
    y_train = train["target"]

    model = lgb.LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        num_leaves=15,
        min_child_samples=5,
        random_state=42,
        verbose=-1
    )

    model.fit(X_train, y_train)
    print(f"model trained on {len(train)} rows ({train['date'].min().date()} to {train['date'].max().date()})")
    return model


# ─── STEP 4: GENERATE LIVE PREDICTIONS ────────────────────────────────────────

def generate_live_predictions(model, combined_prices, factor_table_historical):
    """
    Generate predictions for each month in the live period.
    Handles target computation carefully for live months.
    """
    print("\ngenerating live predictions...")

    # build factor table for combined period WITHOUT dropping NaN targets
    # we need to keep live months even if their target is NaN
    print("resampling to monthly prices...")
    monthly_prices = get_monthly_prices(combined_prices)

    print("\nDEBUG monthly price series:")
    print(f"monthly prices shape: {monthly_prices.shape}")
    print(f"\nlast 6 monthly rows, first 5 tickers:")
    print(monthly_prices.tail(6).iloc[:, :5])
    print(f"\nmissing values in last 6 months:")
    print(monthly_prices.tail(6).isnull().sum().sum())
    print(f"\nunique values in last month:")
    print(monthly_prices.iloc[-1].nunique())

    print("computing factors...")
    momentum_6m    = compute_momentum_6m(monthly_prices)
    momentum_3m    = compute_momentum_3m(monthly_prices)
    reversal       = compute_reversal(monthly_prices)
    volatility     = compute_volatility(combined_prices)
    size           = compute_size(monthly_prices)
    price_to_high  = compute_price_to_high(monthly_prices)
    mean_reversion = compute_mean_reversion(monthly_prices)
    target         = compute_target(monthly_prices)

    print("normalizing factors cross-sectionally...")
    momentum_6m    = cross_sectional_normalize(momentum_6m)
    momentum_3m    = cross_sectional_normalize(momentum_3m)
    reversal       = cross_sectional_normalize(reversal)
    volatility     = cross_sectional_normalize(volatility)
    size           = cross_sectional_normalize(size)
    price_to_high  = cross_sectional_normalize(price_to_high)
    mean_reversion = cross_sectional_normalize(mean_reversion)

    def stack(df, name):
        return df.stack().rename(name)

    combined_factors = pd.concat([
        stack(momentum_6m,    "momentum_6m"),
        stack(momentum_3m,    "momentum_3m"),
        stack(reversal,       "reversal"),
        stack(volatility,     "volatility"),
        stack(size,           "size"),
        stack(price_to_high,  "price_to_high"),
        stack(mean_reversion, "mean_reversion"),
        stack(target,         "target"),
    ], axis=1)

    combined_factors.index.names = ["date", "ticker"]
    combined_factors = combined_factors.reset_index()

    # drop rows where FEATURES are NaN but keep rows where only target is NaN
    # this preserves live months that don't have a known next-month return yet
    combined_factors = combined_factors.dropna(subset=FEATURES)

    # filter to live period
    live_factors = combined_factors[
        combined_factors["date"] >= "2024-01-01"
    ].copy()

    print(f"live factor rows: {len(live_factors)}")
    print(f"live months: {live_factors['date'].nunique()}")
    print(f"months with known targets: {live_factors.dropna(subset=['target'])['date'].nunique()}")
    print(f"months with unknown targets: {live_factors[live_factors['target'].isna()]['date'].nunique()}")

    # generate predictions
    X_live = live_factors[FEATURES]
    live_factors["predicted"] = model.predict(X_live)
    
    # debug: check factor score distribution in live period
    print("\nDEBUG — factor score distribution for most recent live month:")
    latest_month = live_factors["date"].max()
    latest       = live_factors[live_factors["date"] == latest_month]
    print(latest[FEATURES].describe())
    print(f"\nunique predicted values: {live_factors['predicted'].nunique()}")
    print(f"predicted value range: {live_factors['predicted'].min():.6f} to {live_factors['predicted'].max():.6f}")
    print(f"\nsample of live factor scores:")
    print(latest[["ticker"] + FEATURES].head(10).to_string())

    return live_factors, combined_factors


# ─── STEP 5: EVALUATE LIVE PERFORMANCE ────────────────────────────────────────

def evaluate_live_performance(live_predictions):
    """
    Evaluate model performance on live data.

    For months where actual returns are known (all of 2024, early 2025)
    we can compute IC and portfolio performance.

    For the most recent month where next month's return isn't known yet
    we just show the predictions — what the model would buy/short.
    """
    
    print("\n" + "=" * 60)
    print("LIVE TEST RESULTS — Jan 2024 to May 2025")
    print("=" * 60)

    # separate months where target is known vs unknown
    # months where we know the actual return (target is not NaN)
    known   = live_predictions[live_predictions["target"].notna()].copy()
    # months where we don't know yet (most recent prediction)
    unknown = live_predictions[live_predictions["target"].isna()].copy()

    print(f"\nmonths with known outcomes:   {known['date'].nunique()}")
    print(f"months with unknown outcomes: {unknown['date'].nunique()}")

    if len(known) > 0:
        # compute IC on known months
        monthly_ic = []
        for date, group in known.groupby("date"):
            if len(group) < 5:
                continue
            ic, _ = spearmanr(group["predicted"], group["target"])
            monthly_ic.append({"date": date, "ic": ic})

        ic_df      = pd.DataFrame(monthly_ic)
        ic_df      = ic_df.dropna(subset=["ic"])
        mean_ic    = ic_df["ic"].mean()
        std_ic     = ic_df["ic"].std()
        n          = len(ic_df)
        t_stat     = mean_ic / (std_ic / np.sqrt(n)) if n > 1 else 0
        pct_pos    = (ic_df["ic"] > 0).mean()

        print(f"\nlive rank IC results:")
        print(f"  mean IC:      {mean_ic:.4f}")
        print(f"  IC std:       {std_ic:.4f}")
        print(f"  t-statistic:  {t_stat:.4f}")
        print(f"  IC > 0:       {pct_pos:.1%}")
        print(f"  months:       {n}")

        # monthly IC table
        ic_df = ic_df.dropna(subset=["ic", "date"])
        print(f"\nmonthly IC breakdown:")
        print(f"  {'month':<12} {'IC':>8} {'signal'}")
        print(f"  {'-'*35}")
        for _, row in ic_df.iterrows():
            signal = "✓ positive" if row["ic"] > 0 else "✗ negative"
            print(f"  {str(row['date'])[:7]:<12} {row['ic']:>8.4f}  {signal}")

        # portfolio performance
        returns_df = backtest(known, top_pct=0.10)
        returns_df = apply_transaction_costs(
            returns_df, known, cost_per_trade=0.002
        )

        print("\n--- LIVE GROSS PERFORMANCE ---")
        compute_performance(returns_df, net=False)

        print("\n--- LIVE NET PERFORMANCE ---")
        compute_performance(returns_df, net=True)

    # show current month predictions (what to buy/short)
    show_current_predictions(live_predictions)

    return ic_df if len(known) > 0 else None


def show_current_predictions(live_predictions):
    """
    Show the most recent month's buy and short recommendations.
    This is what the model would actually trade right now.
    """
    latest_month = live_predictions["date"].max()
    latest       = live_predictions[
        live_predictions["date"] == latest_month
    ].sort_values("predicted", ascending=False)

    n        = len(latest)
    top_n    = max(1, int(n * 0.10))

    long_portfolio  = latest.head(top_n)
    short_portfolio = latest.tail(top_n)

    print(f"\n{'=' * 60}")
    print(f"CURRENT PREDICTIONS — {str(latest_month)[:7]}")
    print(f"(model's recommendations for next month)")
    print(f"{'=' * 60}")

    print(f"\nLONG PORTFOLIO (top {top_n} stocks — model expects outperformance):")
    print(f"  {'rank':<6} {'ticker':<15} {'predicted score':>15}")
    print(f"  {'-'*40}")
    for i, (_, row) in enumerate(long_portfolio.iterrows(), 1):
        print(f"  {i:<6} {row['ticker']:<15} {row['predicted']:>15.4f}")

    print(f"\nSHORT PORTFOLIO (bottom {top_n} stocks — model expects underperformance):")
    print(f"  {'rank':<6} {'ticker':<15} {'predicted score':>15}")
    print(f"  {'-'*40}")
    for i, (_, row) in enumerate(short_portfolio.iterrows(), 1):
        print(f"  {i:<6} {row['ticker']:<15} {row['predicted']:>15.4f}")


# ─── STEP 6: COMPARE LIVE VS BACKTEST ─────────────────────────────────────────

def compare_live_vs_backtest(live_ic, backtest_ic=0.0275):
    """
    Compare live test IC against backtest IC.
    Is the model performing as expected on new data?
    """
    print(f"\n{'=' * 60}")
    print("LIVE TEST vs BACKTEST COMPARISON")
    print(f"{'=' * 60}")

    print(f"\n  backtest mean IC (2008-2023): {backtest_ic:.4f}")
    print(f"  live test mean IC (2024-2025): {live_ic:.4f}")
    print(f"  difference:                    {live_ic - backtest_ic:+.4f}")

    if live_ic > backtest_ic * 0.7:
        print("\n  verdict: GOOD — live IC within 30% of backtest IC")
        print("           model is generalizing well to new data")
    elif live_ic > 0:
        print("\n  verdict: ACCEPTABLE — live IC positive but below backtest")
        print("           some performance decay expected, model still useful")
    else:
        print("\n  verdict: CONCERNING — live IC negative")
        print("           model may not be generalizing to current market conditions")
        print("           consider retraining or adding new features")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ── download live data ──────────────────────────────────────────────────
    print("=" * 60)
    print("STEP 1: DOWNLOAD LIVE PRICE DATA")
    print("=" * 60)

    if not os.path.exists("data/prices_live.csv"):
        kite               = get_kite()
        tickers, _         = get_nifty500_tickers()
        token_map, valid   = get_instrument_tokens(kite, tickers)
        live_prices        = download_live_prices(kite, valid, token_map)
    else:
        live_prices = load_live_prices()
        print("loaded cached live prices")

    # ── load historical data ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 2: LOAD HISTORICAL DATA")
    print("=" * 60)

    historical_prices = pd.read_csv(
        "data/prices.csv", index_col=0, parse_dates=True
    )
    print(f"historical prices: {historical_prices.shape}")

    factor_table = pd.read_csv(
        "features/factors.csv", parse_dates=["date"]
    )
    print(f"historical factors: {factor_table.shape}")

    # ── combine price series ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 3: COMBINE HISTORICAL + LIVE PRICES")
    print("=" * 60)

    combined_prices = build_combined_prices(historical_prices, live_prices)
    print(f"\nDEBUG combined prices:")
    print(f"  total rows: {combined_prices.shape[0]}")
    print(f"  historical rows: {historical_prices.shape[0]}")
    print(f"  live rows: {live_prices.shape[0]}")
    print(f"  expected rows: ~{historical_prices.shape[0] + live_prices.shape[0] - 1}")
    print(f"  first date: {combined_prices.index[0]}")
    print(f"  last date: {combined_prices.index[-1]}")
    print(f"  date range length check: {(combined_prices.index[-1] - combined_prices.index[0]).days} days")

    # ── train final model ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 4: TRAIN FINAL MODEL ON 2005-2023")
    print("=" * 60)

    final_model = train_final_model(factor_table)

    # ── generate live predictions ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 5: GENERATE LIVE PREDICTIONS")
    print("=" * 60)

    live_predictions, combined_factors = generate_live_predictions(
        final_model, combined_prices, factor_table
    )

    # save live predictions
    os.makedirs("outputs", exist_ok=True)
    live_predictions.to_csv("outputs/live_predictions.csv", index=False)
    print("saved live predictions to outputs/live_predictions.csv")

    # ── evaluate ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("STEP 6: EVALUATE LIVE PERFORMANCE")
    print("=" * 60)

    ic_df = evaluate_live_performance(live_predictions)

    # ── compare vs backtest ─────────────────────────────────────────────────
    if ic_df is not None and len(ic_df) > 0:
        compare_live_vs_backtest(
            live_ic      = ic_df["ic"].mean(),
            backtest_ic  = 0.0275
        )

    print("\n" + "=" * 60)
    print("LIVE TEST COMPLETE")
    print("=" * 60)
    
    
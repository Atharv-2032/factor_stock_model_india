import pandas as pd
import numpy as np

# ─── PRICE-BASED FACTORS ──────────────────────────────────────────────────────

def get_monthly_prices(prices):
    """Resample daily prices to monthly — last trading day of each month."""
    monthly = prices.resample("ME").last()
    return monthly


def compute_momentum_6m(monthly_prices):
    """
    6-month momentum excluding most recent month.
    Research shows 6-month lookback works better than 12-month
    for Indian markets due to faster information diffusion.
    """
    momentum = monthly_prices.shift(1).pct_change(6)
    return momentum


def compute_momentum_3m(monthly_prices):
    """
    3-month momentum excluding most recent month.
    Captures medium-term trend — distinct signal from 6-month momentum
    in Indian markets.
    """
    momentum = monthly_prices.shift(1).pct_change(3)
    return momentum


def compute_reversal(monthly_prices):
    """
    1-month reversal — last month's return inverted.
    Short-term mean reversion. Stronger effect in Indian markets
    than in US markets.
    """
    reversal = -monthly_prices.pct_change(1)
    return reversal


def compute_volatility(daily_prices):
    """
    90-day rolling volatility inverted.
    Using 90 days instead of 60 for Indian markets —
    provides more stable estimate given higher baseline volatility.
    """
    daily_returns = daily_prices.pct_change()
    rolling_vol   = daily_returns.rolling(90).std()
    monthly_vol   = rolling_vol.resample("ME").last()
    volatility    = -monthly_vol
    return volatility


def compute_size(monthly_prices):
    """
    Log price inverted as size proxy.
    Smaller companies tend to outperform — size premium
    is well documented in Indian markets.
    """
    size = -np.log(monthly_prices)
    return size


def compute_price_to_high(monthly_prices):
    """
    52-week price to high ratio.
    How close is the current price to its 52-week high?
    Stocks near their 52-week high tend to continue outperforming —
    this captures a different dimension of momentum
    documented specifically in emerging markets.
    """
    # rolling 12-month high
    rolling_high   = monthly_prices.rolling(12).max()
    price_to_high  = monthly_prices / rolling_high
    return price_to_high


def compute_mean_reversion(monthly_prices):
    """
    3-month mean reversion relative to 12-month trend.
    Captures stocks that have pulled back from their longer trend —
    potential bounce candidates.
    price / 12-month moving average - 1
    When negative: stock is below its long-term trend → potential reversion
    Inverted so below-trend stocks score higher.
    """
    ma_12         = monthly_prices.rolling(12).mean()
    deviation     = (monthly_prices / ma_12) - 1
    mean_rev      = -deviation   # invert: below trend = higher score
    return mean_rev


def cross_sectional_normalize(df):
    """
    Normalize each factor cross-sectionally every month.
    Convert raw scores to percentile ranks [0, 1].
    """
    return df.rank(axis=1, pct=True)


def compute_target(monthly_prices):
    """
    Target: next month's excess return.
    Excess return = stock return minus cross-sectional mean.
    shift(-1) ensures each row's target is the NEXT month's return.
    """
    monthly_returns = monthly_prices.pct_change()
    excess_returns  = monthly_returns.sub(
        monthly_returns.mean(axis=1), axis=0
    )
    target          = excess_returns.shift(-1)
    return target


def build_factor_table(daily_prices):
    """
    Master function. Takes daily prices, returns full factor table.

    Factors:
    - momentum_6m:    6-month trailing return (India-calibrated)
    - momentum_3m:    3-month trailing return (medium-term signal)
    - reversal:       1-month return inverted
    - volatility:     90-day return std dev inverted
    - size:           log price inverted
    - price_to_high:  proximity to 52-week high
    - mean_reversion: deviation from 12-month moving average inverted
    """
    print("resampling to monthly prices...")
    monthly_prices = get_monthly_prices(daily_prices)

    print("computing factors...")
    momentum_6m    = compute_momentum_6m(monthly_prices)
    momentum_3m    = compute_momentum_3m(monthly_prices)
    reversal       = compute_reversal(monthly_prices)
    volatility     = compute_volatility(daily_prices)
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

    print("stacking into long format table...")

    def stack(df, name):
        return df.stack().rename(name)

    factor_table = pd.concat([
        stack(momentum_6m,    "momentum_6m"),
        stack(momentum_3m,    "momentum_3m"),
        stack(reversal,       "reversal"),
        stack(volatility,     "volatility"),
        stack(size,           "size"),
        stack(price_to_high,  "price_to_high"),
        stack(mean_reversion, "mean_reversion"),
        stack(target,         "target"),
    ], axis=1)

    factor_table.index.names = ["date", "ticker"]
    factor_table = factor_table.reset_index()

    before = len(factor_table)
    factor_table = factor_table.dropna()
    after  = len(factor_table)
    print(f"dropped {before - after} rows with missing values")
    print(f"final table shape: {factor_table.shape}")

    return factor_table


if __name__ == "__main__":
    import os
    from src.data import load_prices

    prices = load_prices()

    factor_table = build_factor_table(prices)

    os.makedirs("features", exist_ok=True)
    factor_table.to_csv("features/factors.csv", index=False)
    print("saved to features/factors.csv")
    print(factor_table.head(10))
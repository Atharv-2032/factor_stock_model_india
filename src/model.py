import pandas as pd
import numpy as np
import lightgbm as lgb
import os

FEATURES = [
    "momentum_6m", "momentum_3m", "reversal",
    "volatility", "size", "price_to_high", "mean_reversion"
]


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


def walk_forward(df, train_years=3, membership=None):
    """
    Walk-forward validation loop with optional survivorship bias fix.

    If membership table is provided, each month only uses stocks
    that were actually in the index at that point in time.
    This eliminates survivorship bias.
    """
    all_months  = sorted(df["date"].unique())
    start_idx   = train_years * 12
    test_months = all_months[start_idx:]

    print(f"total months available:  {len(all_months)}")
    print(f"first training ends:     {all_months[start_idx - 1].strftime('%Y-%m')}")
    print(f"first prediction month:  {test_months[0].strftime('%Y-%m')}")
    print(f"last prediction month:   {test_months[-1].strftime('%Y-%m')}")
    print(f"total prediction months: {len(test_months)}")
    print(f"survivorship bias fix:   {'enabled' if membership is not None else 'disabled'}")
    print(f"\nrunning walk-forward loop...")

    all_predictions = []

    for i, test_month in enumerate(test_months):

        # get valid tickers for this month if membership table provided
        if membership is not None:
            # find the closest membership date
            membership_dates = membership.index
            closest_date = membership_dates[
                membership_dates <= pd.Timestamp(test_month)
            ]

            if len(closest_date) > 0:
                valid_tickers = membership.columns[
                    membership.loc[closest_date[-1]]
                ].tolist()
            else:
                valid_tickers = None
        else:
            valid_tickers = None

        # filter factor table to valid tickers this month
        if valid_tickers is not None:
            train_data = df[
                (df["date"] < test_month) &
                (df["ticker"].isin(valid_tickers))
            ]
            test_data = df[
                (df["date"] == test_month) &
                (df["ticker"].isin(valid_tickers))
            ]
        else:
            train_data = df[df["date"] < test_month]
            test_data  = df[df["date"] == test_month]

        if len(test_data) == 0:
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
            n_stocks = len(test_data)
            print(f"  completed {i + 1}/{len(test_months)} months "
                  f"— up to {test_month.strftime('%Y-%m')} "
                  f"({n_stocks} stocks this month)")

    predictions = pd.concat(all_predictions, ignore_index=True)
    print(f"\nwalk-forward complete")
    print(f"total predictions: {len(predictions)}")

    return predictions


def save_predictions(predictions, path="outputs/predictions.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    predictions.to_csv(path, index=False)
    print(f"saved predictions to {path}")


def load_predictions(path="outputs/predictions.csv"):
    predictions = pd.read_csv(path, parse_dates=["date"])
    print(f"loaded predictions: {predictions.shape}")
    return predictions
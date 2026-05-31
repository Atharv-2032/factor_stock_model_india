import os
import time
import datetime
import pandas as pd
import numpy as np
import requests
from kiteconnect import KiteConnect
from dotenv import load_dotenv
from src.auth import get_kite

load_dotenv()

START_DATE = datetime.date(2005, 1, 1)
END_DATE   = datetime.date(2024, 1, 1)


# ─── STEP 1: GET NIFTY 100 TICKERS ────────────────────────────────────────────

def get_nifty500_tickers():
    """
    Download current Nifty 500 constituent list from NSE.
    """
    print("fetching Nifty 500 tickers from NSE...")

    url     = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept":     "text/html,application/xhtml+xml"
    }

    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()

        from io import StringIO
        df      = pd.read_csv(StringIO(response.text))
        tickers = df["Symbol"].str.strip().tolist()
        print(f"found {len(tickers)} tickers")
        return tickers, df

    except Exception as e:
        print(f"NSE direct download failed: {e}")
        print("falling back to hardcoded list...")
        return get_nifty500_tickers_fallback()


def get_nifty500_tickers_fallback():
    """
    Hardcoded Nifty 500 tickers as fallback.
    """
    tickers = [
        "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
        "HINDUNILVR", "ITC", "SBIN", "BAJFINANCE", "BHARTIARTL",
        "KOTAKBANK", "LT", "AXISBANK", "ASIANPAINT", "MARUTI",
        "TITAN", "SUNPHARMA", "ULTRACEMCO", "WIPRO", "NESTLEIND",
        "POWERGRID", "NTPC", "TECHM", "HCLTECH", "INDUSINDBK",
        "TATAMOTORS", "TATASTEEL", "JSWSTEEL", "ADANIPORTS", "COALINDIA",
        "DRREDDY", "CIPLA", "DIVISLAB", "BAJAJFINSV", "SBILIFE",
        "HDFCLIFE", "BRITANNIA", "EICHERMOT", "HEROMOTOCO", "BPCL",
        "ONGC", "IOC", "GRASIM", "HINDALCO", "VEDL",
        "ADANIENT", "ADANIGREEN", "ADANITRANS", "APOLLOHOSP", "BAJAJ-AUTO",
        "BANKBARODA", "BERGEPAINT", "BIOCON", "BOSCHLTD", "CANBK",
        "CHOLAFIN", "COLPAL", "DABUR", "DMART", "GAIL",
        "GODREJCP", "GODREJPROP", "HAL", "HAVELLS", "ICICIPRULI",
        "IDFCFIRSTB", "INDUSTOWER", "IRCTC", "JINDALSTEL", "JUBLFOOD",
        "LICI", "LUPIN", "M&M", "MARICO", "MCDOWELL-N",
        "MUTHOOTFIN", "NAUKRI", "NMDC", "PAGEIND", "PEL",
        "PERSISTENT", "PETRONET", "PFC", "PIIND", "PNB",
        "POLYCAB", "RECLTD", "SAIL", "SHREECEM", "SIEMENS",
        "SRF", "TATACONSUM", "TATAPOWER", "TORNTPHARM", "TRENT",
        "TVSMOTOR", "UBL", "UCOBANK", "UNIONBANK", "UPL",
        "VOLTAS", "WHIRLPOOL", "ZOMATO", "ZYDUSLIFE", "ABCAPITAL",
        "ABFRL", "ACC", "AIAENG", "ALKEM", "AMBUJACEM",
        "APLAPOLLO", "APTUS", "ASTRAL", "ATUL", "AUBANK",
        "AUROPHARMA", "BALKRISIND", "BANDHANBNK", "BEL", "BHARATFORG",
        "BHEL", "BLUESTARCO", "CAMS", "CANFINHOME", "CASTROLIND",
        "CEATLTD", "CENTURYTEX", "CESC", "CGPOWER", "CHAMBLFERT",
        "CONCOR", "COROMANDEL", "CRISIL", "CROMPTON", "CUMMINSIND",
        "CYIENT", "DEEPAKNTR", "DELTACORP", "DIXON", "DLF",
        "ELGIEQUIP", "EMAMILTD", "ENDURANCE", "ENGINERSIN", "ESCORTS",
        "EXIDEIND", "FINCABLES", "FORTIS", "GALAXYSURF", "GMRINFRA",
        "GNFC", "GODFRYPHLP", "GRANULES", "GRAPHITE", "GUJGASLTD",
        "HAPPSTMNDS", "HFCL", "HONAUT", "HUDCO", "IBREALEST",
        "IDBI", "IIFL", "INDIGOPNTS", "INTELLECT", "IPCALAB",
        "IRB", "ISEC", "IEX", "JBCHEPHARM", "JKLAKSHMI",
        "JKPAPER", "JMFINANCIL", "JSWENERGY", "KAJARIACER", "KALPATPOWR",
        "KANSAINER", "KEC", "KPITTECH", "KRBL", "L&TFH",
        "LALPATHLAB", "LAURUSLABS", "LAXMIMACH", "LICHSGFIN", "LINDEINDIA",
        "LTTS", "LUXIND", "MANAPPURAM", "MAXHEALTH", "MCX",
        "METROPOLIS", "MFSL", "MGL", "MOTILALOFS", "MPHASIS",
        "MRF", "MRPL", "NATCOPHARM", "NATIONALUM", "NAVINFLUOR",
        "NBCC", "NCC", "NIACL", "NLCINDIA", "OBEROIRLTY",
        "OFSS", "OIL", "OLECTRA", "ORIENTCEM", "PGHH",
        "PHOENIXLTD", "PIDILITIND", "PRESTIGE", "PRINCEPIPE", "PVRINOX",
        "RADICO", "RAILTEL", "RAJESHEXPO", "RALLIS", "RAMCOCEM",
        "RITES", "ROSSARI", "RBLBANK", "SAFARI", "SCHAEFFLER",
        "SEQUENT", "SJVN", "SKFINDIA", "SOBHA", "SONACOMS",
        "SPARC", "STARHEALTH", "STLTECH", "SUBROS", "SUMICHEM",
        "SUNDARMFIN", "SUPREMEIND", "SURYAROSNI", "SUZLON", "SYMPHONY",
        "TANLA", "TATACHEM", "TATAELXSI", "TATAINVEST", "TATATECH",
        "TEAMLEASE", "THYROCARE", "TIMKEN", "TITAGARH", "TORNTPOWER",
        "TRIDENT", "UNIPARTS", "UTIAMC", "VGUARD", "VIPIND",
        "VMART", "VSTIND", "WABAG", "WELSPUNIND", "WESTLIFE",
        "WONDERLA", "ZEEL", "ZENTEC", "RKFORGE", "JYOTHYLAB",
        "MMTC", "PATANJALI", "KAYNES", "SYNGENE", "FRETAIL",
        "NUVOCO", "MEDANTA", "DEVYANI", "SAPPHIRE", "BIKAJI"
    ]
    print(f"loaded {len(tickers)} hardcoded tickers")
    return tickers, None


# ─── STEP 2: GET NSE CONSTITUENT HISTORY ──────────────────────────────────────

def get_constituent_history():
    """
    Download historical Nifty 500 constituent changes from NSE.
    Returns a DataFrame with columns: date, symbol, action (added/removed)

    This is the survivorship bias fix — we know exactly which stocks
    were in the index on each date.
    """
    print("fetching Nifty 500 constituent history from NSE...")

    url     = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
    headers = {"User-Agent": "Mozilla/5.0"}

    # NSE publishes index changes — we build a point-in-time membership table
    # For dates where we don't have exact history, we use the current list
    # and note this as a limitation

    changes_url = "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv"

    try:
        response = requests.get(changes_url, headers=headers, timeout=10)
        df       = pd.read_csv(pd.io.common.BytesIO(response.content))
        print(f"constituent history loaded: {len(df)} records")
        return df
    except Exception as e:
        print(f"could not load constituent history: {e}")
        print("will use current composition for all periods")
        print("note: this is a known limitation — partial survivorship bias remains")
        return None


def build_membership_table(tickers, start_date, end_date):
    """
    Build a month-by-month membership table.
    For each month, which stocks were in Nifty 500?

    Without full historical constituent data, we use the current
    composition for all months — acknowledging survivorship bias.
    With NSE constituent history, this becomes point-in-time accurate.
    """
    months = pd.date_range(start=start_date, end=end_date, freq="ME")

    # for now: current composition for all months
    # when NSE history is available this gets updated month by month
    membership = pd.DataFrame(
        True,
        index=months,
        columns=tickers
    )

    print(f"built membership table: {membership.shape}")
    return membership


# ─── STEP 3: DOWNLOAD PRICES VIA ZERODHA ──────────────────────────────────────

def get_instrument_tokens(kite, tickers):
    """
    Zerodha identifies stocks by instrument tokens, not ticker symbols.
    This function maps ticker symbols to their instrument tokens.
    """
    print("fetching instrument tokens...")

    instruments = kite.instruments("NSE")
    df          = pd.DataFrame(instruments)

    # filter to equity stocks only
    df          = df[df["instrument_type"] == "EQ"]

    # create mapping: symbol → instrument_token
    token_map   = df.set_index("tradingsymbol")["instrument_token"].to_dict()

    found     = []
    not_found = []

    for ticker in tickers:
        if ticker in token_map:
            found.append(ticker)
        else:
            not_found.append(ticker)

    if not_found:
        print(f"tickers not found in NSE instruments: {len(not_found)}")
        print(f"examples: {not_found[:5]}")

    print(f"found tokens for {len(found)}/{len(tickers)} tickers")
    return token_map, found


def download_single_stock(kite, ticker, token, start_date, end_date):
    """
    Download daily OHLCV data for one stock via Zerodha.
    Zerodha limits historical data to 2000 candles per request (~5.5 years)
    so we download in chunks for long periods.
    """
    all_data = []

    # break into yearly chunks to handle Zerodha's 2000 candle limit
    current = start_date
    while current < end_date:
        chunk_end = min(
            datetime.date(current.year + 1, 1, 1),
            end_date
        )

        try:
            records = kite.historical_data(
                instrument_token = token,
                from_date        = current,
                to_date          = chunk_end,
                interval         = "day"
            )

            if records:
                chunk_df = pd.DataFrame(records)
                all_data.append(chunk_df)

        except Exception as e:
            # silently skip — will be caught as missing data later
            pass

        current   = chunk_end
        time.sleep(0.1)  # rate limit: 10 requests per second max

    if not all_data:
        return None

    df              = pd.concat(all_data, ignore_index=True)
    df["date"]      = pd.to_datetime(df["date"]).dt.date
    df              = df.set_index("date")["close"]
    
    # remove duplicate dates — keep last entry
    df              = df[~df.index.duplicated(keep="last")]
    df.name         = ticker

    return df


def download_all_prices(kite, tickers, token_map, start_date, end_date):
    """
    Download daily closing prices for all tickers.
    Shows progress and handles failures gracefully.
    """
    print(f"\ndownloading prices for {len(tickers)} tickers...")
    print(f"period: {start_date} to {end_date}")
    print("this will take 20-40 minutes — Zerodha rate limits requests\n")

    all_series  = []
    failed      = []

    for i, ticker in enumerate(tickers):
        token = token_map.get(ticker)
        if not token:
            failed.append(ticker)
            continue

        # skip if already downloaded
        cache_path = f"data/raw/{ticker}.csv"
        if os.path.exists(cache_path):
            series = pd.read_csv(cache_path, index_col=0, parse_dates=True).squeeze()
            series.name = ticker
            all_series.append(series)
            continue

        series = download_single_stock(kite, ticker, token, start_date, end_date)

        if series is not None and len(series) > 100:
            # save individual stock to cache
            os.makedirs("data/raw", exist_ok=True)
            series.to_csv(cache_path)
            all_series.append(series)
        else:
            failed.append(ticker)

        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(tickers)} done — {len(all_series)} successful, {len(failed)} failed")

    print(f"\ndownload complete")
    print(f"successful: {len(all_series)}")
    print(f"failed:     {len(failed)}")

    if failed:
        print(f"failed tickers: {failed[:10]}{'...' if len(failed) > 10 else ''}")

    prices = pd.concat(all_series, axis=1, sort = True)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    
    # remove any duplicate index entries
    prices = prices[~prices.index.duplicated(keep="last")]

    return prices


# ─── STEP 4: CLEAN PRICES ─────────────────────────────────────────────────────

def clean_prices(prices, max_missing=0.20):
    """
    Clean price data:
    - drop tickers with more than max_missing % of data missing
    - forward fill then backward fill remaining gaps
    """
    missing_pct = prices.isnull().mean()
    bad_tickers = missing_pct[missing_pct > max_missing].index.tolist()

    if bad_tickers:
        print(f"dropping {len(bad_tickers)} tickers with >{max_missing:.0%} missing data")
        prices = prices.drop(columns=bad_tickers)

    prices = prices.ffill()
    prices = prices.bfill()

    print(f"clean data shape: {prices.shape}")
    print(f"missing values:   {prices.isnull().sum().sum()}")
    print(f"date range:       {prices.index[0].date()} to {prices.index[-1].date()}")

    return prices


# ─── STEP 5: SAVE AND LOAD ────────────────────────────────────────────────────

def save_prices(prices, path="data/prices.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prices.to_csv(path)
    print(f"saved to {path}")


def load_prices(path="data/prices.csv"):
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    print(f"loaded prices: {prices.shape}")
    return prices


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    kite = get_kite()
    tickers, ticker_df = get_nifty500_tickers()

    os.makedirs("data", exist_ok=True)
    if ticker_df is not None:
        ticker_df.to_csv("data/nifty500_tickers.csv", index=False)

    token_map, valid_tickers = get_instrument_tokens(kite, tickers)

    prices = download_all_prices(
        kite, valid_tickers, token_map, START_DATE, END_DATE
    )

    prices = clean_prices(prices)
    save_prices(prices)
    prices = load_prices()
    print(prices.tail())
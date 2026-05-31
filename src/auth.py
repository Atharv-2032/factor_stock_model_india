import os
import webbrowser
from kiteconnect import KiteConnect
from dotenv import load_dotenv, set_key

load_dotenv()

def get_kite():
    """
    Returns an authenticated KiteConnect instance.
    Uses saved access token if available and valid.
    Call generate_access_token() first each day.
    """
    api_key    = os.getenv("ZERODHA_API_KEY")
    api_secret = os.getenv("ZERODHA_SECRET_KEY")

    if not api_key or not api_secret:
        raise ValueError("ZERODHA_API_KEY and ZERODHA_SECRET_KEY not found in .env")

    kite = KiteConnect(api_key=api_key)

    access_token = os.getenv("ZERODHA_ACCESS_TOKEN")
    if not access_token:
        raise ValueError(
            "No access token found. Run: python3 -m src.auth"
        )

    kite.set_access_token(access_token)
    return kite

def generate_access_token():
    """
    Interactive flow to generate a fresh access token.
    Run this once each day before using any data functions.
    """
    api_key    = os.getenv("ZERODHA_API_KEY")
    api_secret = os.getenv("ZERODHA_SECRET_KEY")

    if not api_key or not api_secret:
        raise ValueError("ZERODHA_API_KEY and ZERODHA_SECRET_KEY not found in .env")

    kite        = KiteConnect(api_key=api_key)
    login_url   = kite.login_url()

    print("\n" + "=" * 60)
    print("step 1: opening Zerodha login in your browser...")
    print("        log in with your credentials + TOTP")
    print("=" * 60)

    webbrowser.open(login_url)

    print("\nstep 2: after logging in, you will be redirected to:")
    print("        http://127.0.0.1:5000/?request_token=XXXXXXXX&...")
    print("\n        the page will show an error — that is expected.")
    print("        copy the full URL from your browser address bar.")

    redirect_url = input("\npaste the full redirect URL here: ").strip()

    # extract request_token from URL
    # URL looks like: http://127.0.0.1:5000/?request_token=abc123&action=login&status=success
    try:
        request_token = redirect_url.split("request_token=")[1].split("&")[0]
        print(f"\nextracted request_token: {request_token[:8]}...")
    except IndexError:
        raise ValueError(
            "could not extract request_token from URL. "
            "make sure you copied the full URL including ?request_token=..."
        )

    # exchange for access token
    print("\nstep 3: exchanging for access token...")
    data         = kite.generate_session(request_token, api_secret=api_secret)
    access_token = data["access_token"]

    # save to .env
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    set_key(env_path, "ZERODHA_ACCESS_TOKEN", access_token)

    print(f"access token saved to .env")
    print(f"token: {access_token[:8]}...")
    print("\nauthentication complete. token valid until midnight IST.")
    print("=" * 60)

    return access_token

def verify_connection():
    """
    Quick check that authentication is working.
    Prints your Zerodha profile name.
    """
    try:
        kite    = get_kite()
        profile = kite.profile()
        print(f"\nconnected as: {profile['user_name']}")
        print(f"user id:      {profile['user_id']}")
        print(f"email:        {profile['email']}")
        print("authentication verified successfully")
        return True
    except Exception as e:
        print(f"authentication failed: {e}")
        return False


if __name__ == "__main__":
    generate_access_token()
    verify_connection()



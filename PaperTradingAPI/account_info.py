from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetAssetsRequest
from dotenv import load_dotenv
import os

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("API_KEY")
secret_key = os.getenv("SECRET_KEY")
if not api_key or not secret_key:
    raise ValueError(
        "Missing Alpaca credentials. Set API_KEY and SECRET_KEY in PaperTradingAPI/.env"
    )

trading_client = TradingClient(api_key, secret_key, paper=True)
# Get our account information.
account = trading_client.get_account()

# Check if our account is restricted from trading.
if account.trading_blocked:
    print('Account is currently restricted from trading.')

# Check how much money we can use to open new positions.
print('${} is available as buying power.'.format(account.buying_power))

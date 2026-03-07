from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest, LimitOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from dotenv import load_dotenv
import sys
import os
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("API_KEY")
secret_key = os.getenv("SECRET_KEY")
if not api_key or not secret_key:
    raise ValueError(
        "Missing Alpaca credentials. Set API_KEY and SECRET_KEY in PaperTradingAPI/.env"
    )
trading_client = TradingClient(api_key, secret_key, paper=True)

# preparing market order
market_order_data = MarketOrderRequest(
    symbol="SPY",
    qty=0.023,
    side=OrderSide.BUY,
    time_in_force=TimeInForce.DAY
)

# Market order
market_order = trading_client.submit_order(
    order_data=market_order_data
)

# preparing limit order
# limit_order_data = LimitOrderRequest(
#     symbol="BTC/USD",
#     limit_price=17000,
#     notional=4000,
#     side=OrderSide.SELL,
#     time_in_force=TimeInForce.GTC
# )

# Limit order
# limit_order = trading_client.submit_order(
#     order_data=limit_order_data
# )

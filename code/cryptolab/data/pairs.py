"""The fixed universe of USDT spot pairs for training and the dry run.

Selection method (see scripts/list_usdt_pairs.py and scripts/rank_liquidity_oct2022.py):

1. Enumerate every symbol that has ever had a monthly kline archive on
   data.binance.vision (735 *USDT symbols), not today's live exchangeInfo list.
   Using today's list would only keep pairs that survived to today, biasing the
   training data towards winners (survivorship bias).
2. For each of those, check whether a 1h monthly archive exists for 2022-10 (i.e.
   the pair was actually trading then). 348 were.
3. Drop leveraged tokens (*UP/*DOWN/*BULL/*BEAR, e.g. BTCUPUSDT) and
   stablecoin/fiat pairs (USDC, BUSD, EUR, GBP, ...): they don't have the
   directional price behaviour the labels and features are built around.
4. Rank the remainder by Oct-2022 quote volume (USDT traded that month) and take
   the top 30.

All 10 required dry-run pairs (BTC, ETH, SOL, BNB, XRP, DOGE, ADA, AVAX, LINK,
TRX) landed in the top 19 by Oct-2022 liquidity on their own merit -- no forcing
was needed to include them.
"""

# Rank 1-30 by Oct-2022 USDT quote volume. See the paper for the
# volume figures and the raw ranking (data/raw/oct2022_liquidity_rank.csv
# in the original run).
PAIRS = [
    "BTCUSDT",
    "ETHUSDT",
    "DOGEUSDT",
    "XRPUSDT",
    "BNBUSDT",
    "APTUSDT",
    "SOLUSDT",
    "SHIBUSDT",
    "MATICUSDT",
    "LUNCUSDT",
    "ADAUSDT",
    "CHZUSDT",
    "ETCUSDT",
    "ATOMUSDT",
    "LINKUSDT",
    "TRXUSDT",
    "DOTUSDT",
    "LUNAUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "KLAYUSDT",
    "APEUSDT",
    "QNTUSDT",
    "MDXUSDT",
    "PHAUSDT",
    "LTCUSDT",
    "SUSHIUSDT",
    "UNIUSDT",
    "ENSUSDT",
    "GALAUSDT",
]

# The 10 pairs the paper-trading dry run actually trades. Subset of PAIRS.
DRY_RUN_PAIRS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "ADAUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "TRXUSDT",
]

assert set(DRY_RUN_PAIRS) <= set(PAIRS), "dry-run pairs must be a subset of PAIRS"
assert len(PAIRS) == len(set(PAIRS)) == 30

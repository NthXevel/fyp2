"""
Data fetching module — Yahoo Finance historical bars.

• Yahoo Finance: daily/weekly data (years of history), 15m limited to ~60 days.
"""
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

from config.settings import STOCK_SYMBOL, DATA_INTERVAL, DATA_DAYS, yahoo_symbol
from utils.db_connector import init_database, load_market_data, upsert_market_data


class DataFetcher:
    def __init__(self, symbol=STOCK_SYMBOL, interval=DATA_INTERVAL):
        self.symbol = symbol
        self.interval = interval
        # Yahoo Finance uses dash notation for crypto (BTC-USD)
        self._yf_symbol = yahoo_symbol(symbol)
        self.ticker = yf.Ticker(self._yf_symbol)
    
    def get_historical_data(self, days=DATA_DAYS, interval=None):
        """
        Fetch historical stock data for the past N days
        
        Args:
            days: Number of days of historical data to fetch
                  (Yahoo Finance max ~60 days for 15m interval)
            interval: Data interval (default from config: '15m')
            
        Returns:
            pd.DataFrame: DataFrame with OHLCV data
        """
        if interval is None:
            interval = self.interval
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            
            # Fetch data from Yahoo Finance at configured interval
            df = yf.download(
                self._yf_symbol,
                start=start_date,
                end=end_date,
                interval=interval,
                progress=False
            )
            
            # Handle MultiIndex columns (when downloading single ticker)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            # Rename columns to match expected format
            df = df.rename(columns={
                'Open': 'open',
                'High': 'high',
                'Low': 'low',
                'Close': 'close',
                'Volume': 'volume',
                'Adj Close': 'adj_close'
            })
            
            # Keep only required columns (handle if Adj Close doesn't exist)
            required_cols = ['open', 'high', 'low', 'close', 'volume']
            available_cols = [col for col in required_cols if col in df.columns]
            df = df[available_cols]
            
            # Reset and clean the index
            df.index.name = 'date'
            
            return df
                
        except Exception as e:
            print(f"Exception occurred while fetching data: {e}")
            return None

    @staticmethod
    def get_alpaca_bars(symbol: str, interval: str = "15m", days: int | None = None,
                        start=None, end=None) -> pd.DataFrame | None:
        """
        Fetch crypto bars from Alpaca's market-data API (free, no API key
        needed for crypto; history starts in 2021). Paging is handled by
        alpaca-py. Returns a DataFrame indexed by UTC bar-open time.
        """
        from alpaca.data.historical import CryptoHistoricalDataClient
        from alpaca.data.requests import CryptoBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        units = {"m": TimeFrameUnit.Minute, "Min": TimeFrameUnit.Minute,
                 "h": TimeFrameUnit.Hour, "Hour": TimeFrameUnit.Hour,
                 "d": TimeFrameUnit.Day, "Day": TimeFrameUnit.Day}
        amount = int("".join(ch for ch in interval if ch.isdigit()) or 1)
        unit = units["".join(ch for ch in interval if not ch.isdigit())]

        def _utc(x):
            ts = pd.Timestamp(x)
            return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

        end_ts = _utc(end) if end is not None else pd.Timestamp.now(tz="UTC")
        if start is not None:
            start_ts = _utc(start)
        else:
            start_ts = end_ts - pd.Timedelta(days=days or DATA_DAYS)
        try:
            client = CryptoHistoricalDataClient()
            request = CryptoBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame(amount, unit),
                start=start_ts.to_pydatetime(),
                end=end_ts.to_pydatetime(),
            )
            df = client.get_crypto_bars(request).df
            if df.empty:
                return None
            if isinstance(df.index, pd.MultiIndex):
                df = df.xs(symbol, level="symbol")
            df = df[["open", "high", "low", "close", "volume"]].astype(float)
            df.index = pd.DatetimeIndex(df.index, name="date").tz_convert("UTC")
            return df
        except Exception as e:
            print(f"Exception occurred while fetching Alpaca bars: {e}")
            return None

    def get_historical_data_from_db(self, days=DATA_DAYS, interval=None):
        """Load historical bars from PostgreSQL."""
        if interval is None:
            interval = self.interval
        try:
            init_database()
            return load_market_data(symbol=self.symbol, timeframe=interval, days=days)
        except Exception as e:
            print(f"Exception occurred while loading DB market data: {e}")
            return None

    def save_historical_data_to_db(self, df: pd.DataFrame, interval=None, source="yahoo") -> int:
        """Persist fetched bars into PostgreSQL using upsert semantics."""
        if interval is None:
            interval = self.interval
        try:
            init_database()
            return upsert_market_data(df, symbol=self.symbol, timeframe=interval, source=source)
        except Exception as e:
            print(f"Exception occurred while saving DB market data: {e}")
            return 0
    
    def get_realtime_quote(self):
        """
        Get real-time quote including bid/ask and the latest 15m candle.

        Returns:
            dict: Current stock quote data with bid/ask and 15m bar info
        """
        try:
            # Fetch 1-minute data for the most up-to-date price
            data_1m = self.ticker.history(period='1d', interval='1m')
            # Fetch latest 15m candle
            data_15m = self.ticker.history(period='5d', interval='15m')
            info = self.ticker.info

            if data_1m.empty:
                return None

            latest = data_1m.iloc[-1]
            bid = info.get('bid', None) if info else None
            ask = info.get('ask', None) if info else None
            bid_size = info.get('bidSize', None) if info else None
            ask_size = info.get('askSize', None) if info else None
            spread = round(ask - bid, 4) if bid and ask else None
            prev_close = info.get('previousClose', None) if info else None
            current = latest['Close']
            day_change = round(current - prev_close, 2) if prev_close else None
            day_change_pct = round((current - prev_close) / prev_close * 100, 2) if prev_close else None

            result = {
                'c': current,
                'h': latest['High'],
                'l': latest['Low'],
                'o': latest['Open'],
                'v': latest['Volume'],
                't': int(data_1m.index[-1].timestamp()),
                'bid': bid,
                'bid_size': bid_size,
                'ask': ask,
                'ask_size': ask_size,
                'spread': spread,
                'prev_close': prev_close,
                'day_change': day_change,
                'day_change_pct': day_change_pct,
                'day_high': info.get('dayHigh', None) if info else None,
                'day_low': info.get('dayLow', None) if info else None,
                'fifty_day_avg': info.get('fiftyDayAverage', None) if info else None,
                'two_hundred_day_avg': info.get('twoHundredDayAverage', None) if info else None,
            }

            # Attach latest 15m candle info
            if not data_15m.empty:
                bar = data_15m.iloc[-1]
                result['bar_time'] = str(data_15m.index[-1])
                result['bar_open'] = bar['Open']
                result['bar_high'] = bar['High']
                result['bar_low'] = bar['Low']
                result['bar_close'] = bar['Close']
                result['bar_volume'] = int(bar['Volume'])

            return result
        except Exception as e:
            print(f"Exception occurred while fetching quote: {e}")
            return None
    
    def get_company_info(self):
        """
        Get company information
        
        Returns:
            dict: Company info data
        """
        try:
            info = self.ticker.info
            return {
                'name': info.get('longName', ''),
                'industry': info.get('industry', ''),
                'sector': info.get('sector', ''),
                'marketCap': info.get('marketCap', 0),
                'description': info.get('longBusinessSummary', '')
            }
        except Exception as e:
            print(f"Exception occurred while fetching company info: {e}")
            return None



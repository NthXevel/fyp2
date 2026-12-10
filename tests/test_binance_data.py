import pandas as pd

from utils.binance_data import parse_kline_csv, fill_missing_bars
from config.settings import binance_symbol

ROW = "{t},100.0,101.0,99.0,100.5,12.5,{tc},1250.0,42,6.0,600.0,0\n"


def test_parses_millisecond_and_microsecond_timestamps():
    # Binance switched spot files from ms to µs on 2025-01-01
    ms = ROW.format(t=1735689600000, tc=1735690499999)            # 2025-01-01 00:00 in ms
    us = ROW.format(t=1735690500000000, tc=1735691399999999)      # 2025-01-01 00:15 in µs
    df = parse_kline_csv(ms + us)
    assert list(df.index) == [pd.Timestamp("2025-01-01 00:00", tz="UTC"),
                              pd.Timestamp("2025-01-01 00:15", tz="UTC")]
    assert df["close"].tolist() == [100.5, 100.5]


def test_header_rows_are_ignored():
    header = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    df = parse_kline_csv(header + ROW.format(t=1546300800000, tc=1546301699999))
    assert len(df) == 1


def test_fill_missing_bars_creates_flat_zero_volume_bars():
    idx = pd.to_datetime(["2025-01-01 00:00", "2025-01-01 00:45"], utc=True)
    df = pd.DataFrame({"open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0],
                       "close": [1.5, 2.0], "volume": [5.0, 6.0]}, index=idx)
    out, n = fill_missing_bars(df, "15m")
    assert n == 2 and len(out) == 4
    assert out["close"].iloc[1] == 1.5 and out["volume"].iloc[1] == 0.0


def test_symbol_mapping():
    assert binance_symbol("BTC/USD") == "BTCUSDT"
    assert binance_symbol("eth-usd") == "ETHUSDT"

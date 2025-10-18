#!/usr/bin/env python3
"""
Power Level Strategy Backtester
Simulates the PowerLevelSignalGenerator strategy on historical OANDA data.
"""

from __future__ import annotations

import argparse
import copy
import os
from datetime import datetime, timedelta, timezone
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from power_level_trader import PowerLevelSignalGenerator
from adapters.oanda_adapter import OandaAdapter


STRATEGY_CONFIG: Dict[str, Dict[str, object]] = {
    "GeneralConfig": {
        "TargetInstruments": ["EUR_USD", "GBP_USD"],
    },
    "SessionConfig": {
        "ReferenceTimezone": "America/New_York",
        "AsiaSession_StartTime": "18:00",
        "AsiaSession_EndTime": "00:00",
        "LondonSession_StartTime": "00:00",
        "LondonSession_EndTime": "06:00",
        "NYSession_StartTime": "06:00",
        "NYSession_EndTime": "12:00",
        "MinBarsPerSession": 4,
    },
    "AnalysisConfig": {
        "LookbackBarsM1": 200,
        "FVGScanDepth": 20,
        "SwingLookback": 50,
        "MinDataBars": 20,
        "LevelProximityPips": 5,
        "UseOrderBlocks": True,
    },
    "RiskManagement": {
        "MinRiskRewardRatio": 1.5,
        "TargetRiskRewardRatio": 2.0,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backtest the Power Level strategy using historical OANDA data."
    )
    parser.add_argument("--symbol", required=True, help="Trading instrument symbol (e.g., EUR_USD)")
    parser.add_argument("--start", required=True, help="Backtest start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="Backtest end date (YYYY-MM-DD)")
    parser.add_argument("--equity", type=float, default=10_000.0, help="Starting equity (default: 10000)")
    parser.add_argument("--risk", type=float, default=1.0, help="Risk percentage per trade (default: 1.0)")
    parser.add_argument("--out", default="data_bt", help="Output directory for results (default: data_bt)")
    parser.add_argument(
        "--debug_day",
        action="store_true",
        help="Enable verbose logging for each processed day",
    )
    return parser.parse_args()


def ensure_utc_index(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure DataFrame uses a UTC tz-aware DateTimeIndex."""
    if df is None or df.empty:
        return df

    if not isinstance(df.index, pd.DatetimeIndex):
        timestamp_col = None
        for candidate in ("timestamp", "time", "datetime", "Date", "date"):
            if candidate in df.columns:
                timestamp_col = candidate
                break
        if timestamp_col is None:
            raise ValueError("DataFrame lacks a datetime index and no timestamp column was found.")
        df = df.copy()
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True)
        df = df.set_index(timestamp_col)

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")

    return df.sort_index()


def to_utc_timestamp(value: object) -> pd.Timestamp:
    """Convert a value to a UTC-aware pandas Timestamp."""
    if value is None or pd.isna(value):
        raise ValueError("Timestamp value cannot be None/NaT")
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def get_pip_size(symbol: str) -> float:
    symbol = (symbol or "").upper()
    if symbol.endswith("JPY"):
        return 0.01
    if symbol in {"XAU_USD", "XAG_USD"}:
        return 0.1
    return 0.0001


def pips_to_price(symbol: str, pips: float) -> float:
    return get_pip_size(symbol) * pips


def price_to_pips(symbol: str, price_diff: float) -> float:
    pip_size = get_pip_size(symbol)
    if pip_size == 0:
        return 0.0
    return price_diff / pip_size


def _call_adapter_for_candles(
    oad: OandaAdapter,
    method_names: Sequence[str],
    symbol: str,
    granularity: str,
    start: datetime,
    end: datetime,
) -> Optional[pd.DataFrame]:
    start_arg = start
    end_arg = end
    iso_start = start_arg.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    iso_end = end_arg.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for name in method_names:
        method = getattr(oad, name, None)
        if method is None:
            continue
        call_variants = (
            {"symbol": symbol, "granularity": granularity, "start": start_arg, "end": end_arg},
            {"symbol": symbol, "granularity": granularity, "start": iso_start, "end": iso_end},
            {"instrument": symbol, "granularity": granularity, "start": start_arg, "end": end_arg},
            {"instrument": symbol, "granularity": granularity, "from_time": start_arg, "to_time": end_arg},
            {"instrument": symbol, "granularity": granularity, "from_time": iso_start, "to_time": iso_end},
        )
        for kwargs in call_variants:
            try:
                result = method(**kwargs)
                if result is None:
                    continue
                if isinstance(result, pd.DataFrame):
                    return result
                if isinstance(result, dict) and "candles" in result:
                    return pd.DataFrame(result["candles"])
                if isinstance(result, Iterable) and not isinstance(result, (str, bytes)):
                    return pd.DataFrame(result)
            except TypeError:
                continue
            except Exception:
                continue
    return None


def fetch_ohlc_chunked(
    oad: OandaAdapter,
    symbol: str,
    granularity: str,
    start: datetime,
    end: datetime,
    chunk_days: int = 1,
) -> pd.DataFrame:
    start_ts = to_utc_timestamp(start)
    end_ts = to_utc_timestamp(end)
    start_dt = start_ts.to_pydatetime()
    end_dt = end_ts.to_pydatetime()

    frames: List[pd.DataFrame] = []
    current_start = start_dt
    method_names = (
        "fetch_ohlc",
        "get_ohlc",
        "get_candles",
        "fetch_candles",
        "candles",
    )

    while current_start < end_dt:
        chunk_end = min(current_start + timedelta(days=chunk_days), end_dt)
        df_chunk = _call_adapter_for_candles(
            oad,
            method_names,
            symbol,
            granularity,
            current_start,
            chunk_end,
        )
        if df_chunk is not None and not df_chunk.empty:
            frames.append(ensure_utc_index(df_chunk))
        current_start = chunk_end

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames)
    combined = ensure_utc_index(combined)
    combined = combined.loc[~combined.index.duplicated(keep="last")]
    return combined.sort_index()


def calculate_position_size(
    equity: float,
    risk_percent: float,
    entry_price: float,
    stop_loss: float,
    symbol: str,
) -> float:
    if equity <= 0 or risk_percent <= 0:
        return 0.0
    if entry_price is None or stop_loss is None:
        return 0.0
    risk_cash = equity * (risk_percent / 100.0)
    risk_price = abs(entry_price - stop_loss)
    if risk_price <= 0:
        return 0.0
    units = risk_cash / risk_price
    return float(units)


def _extract_price(row: pd.Series, candidates: Sequence[str]) -> Optional[float]:
    for key in candidates:
        if key in row and pd.notna(row[key]):
            return float(row[key])
    return None


def simulate_trade(
    df_m1: pd.DataFrame,
    signal: Dict[str, object],
    symbol: str,
    spread_pips: float = 0.2,
    slippage_pips: float = 0.1,
    max_hold_minutes: int = 180,
) -> Optional[Dict[str, object]]:
    if df_m1 is None or df_m1.empty or not signal:
        return None

    df = ensure_utc_index(df_m1)
    df = df.sort_index()
    signal_ts = signal.get("timestamp")
    if signal_ts is None:
        return None
    try:
        signal_dt = to_utc_timestamp(signal_ts)
    except Exception:
        return {
            "filled": False,
            "reason": "invalid_signal_timestamp",
        }

    direction_raw = (signal.get("signal") or signal.get("direction") or "").lower()
    if direction_raw in ("buy", "long"):
        direction = "BUY"
    elif direction_raw in ("sell", "short"):
        direction = "SELL"
    else:
        return {
            "filled": False,
            "reason": "unknown_direction",
        }

    timestamps = df.index
    if signal_dt in timestamps:
        entry_pos = timestamps.get_loc(signal_dt)
        if isinstance(entry_pos, slice):
            entry_pos = entry_pos.stop - 1
        elif isinstance(entry_pos, np.ndarray):
            entry_pos = int(entry_pos.max())
        entry_pos += 1
    else:
        entry_pos = timestamps.searchsorted(signal_dt, side="right")
    if entry_pos >= len(df):
        return {
            "filled": False,
            "reason": "no_entry_data",
        }

    half_spread = pips_to_price(symbol, spread_pips) / 2.0
    slippage_price = pips_to_price(symbol, slippage_pips)

    entry_row = df.iloc[entry_pos]
    entry_time = df.index[entry_pos]
    entry_open = _extract_price(entry_row, ("open", "o", "mid_open", "bid_open"))
    if entry_open is None:
        entry_open = float(entry_row.iloc[0])

    if direction == "BUY":
        entry_price = entry_open + half_spread
    else:
        entry_price = entry_open - half_spread

    stop_loss = signal.get("stop_loss")
    take_profit = signal.get("take_profit")
    if stop_loss is None or take_profit is None:
        return {
            "filled": False,
            "reason": "missing_levels",
        }

    stop_loss = float(stop_loss)
    take_profit = float(take_profit)

    max_exit_time = entry_time + timedelta(minutes=max_hold_minutes)
    exit_price = entry_price
    exit_time = entry_time
    outcome = "time_expired"
    reason = "time_stop"

    for pos in range(entry_pos + 1, len(df)):
        row = df.iloc[pos]
        bar_time = df.index[pos]
        high = _extract_price(row, ("high", "h", "mid_high", "bid_high"))
        low = _extract_price(row, ("low", "l", "mid_low", "bid_low"))
        close = _extract_price(row, ("close", "c", "mid_close", "bid_close"))
        if high is None or low is None:
            continue

        stop_hit = False
        target_hit = False
        if direction == "BUY":
            if low <= stop_loss:
                stop_hit = True
            if high >= take_profit:
                target_hit = True
        else:
            if high >= stop_loss:
                stop_hit = True
            if low <= take_profit:
                target_hit = True

        if stop_hit and target_hit:
            distance_to_stop = abs(entry_price - stop_loss)
            distance_to_target = abs(take_profit - entry_price)
            if distance_to_target < distance_to_stop:
                stop_hit = False
            else:
                target_hit = False

        if stop_hit:
            if direction == "BUY":
                exit_price = stop_loss - slippage_price - half_spread
            else:
                exit_price = stop_loss + slippage_price + half_spread
            exit_time = bar_time
            outcome = "stop"
            reason = "stop_hit"
            break

        if target_hit:
            if direction == "BUY":
                exit_price = take_profit - half_spread
            else:
                exit_price = take_profit + half_spread
            exit_time = bar_time
            outcome = "target"
            reason = "target_hit"
            break

        if bar_time >= max_exit_time:
            if close is None:
                close = float(row.iloc[-1])
            if direction == "BUY":
                exit_price = close - half_spread
            else:
                exit_price = close + half_spread
            exit_time = bar_time
            outcome = "time_expired"
            reason = "time_stop"
            break
    else:
        last_row = df.iloc[-1]
        last_close = _extract_price(last_row, ("close", "c", "mid_close", "bid_close"))
        if last_close is None:
            last_close = float(last_row.iloc[-1])
        if direction == "BUY":
            exit_price = last_close - half_spread
        else:
            exit_price = last_close + half_spread
        exit_time = df.index[-1]
        outcome = "data_end"
        reason = "data_exhausted"

    if direction == "BUY":
        pnl_price = exit_price - entry_price
    else:
        pnl_price = entry_price - exit_price

    pnl_pips = price_to_pips(symbol, pnl_price)
    risk_price = abs(entry_price - stop_loss)
    risk_pips = price_to_pips(symbol, risk_price)
    r_multiple = pnl_pips / risk_pips if risk_pips else np.nan

    return {
        "filled": True,
        "direction": direction,
        "entry_time": entry_time,
        "entry_price": entry_price,
        "exit_time": exit_time,
        "exit_price": exit_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "outcome": outcome,
        "reason": reason,
        "pnl_pips": pnl_pips,
        "pnl_price": pnl_price,
        "r_multiple": r_multiple,
        "risk_pips": risk_pips,
    }


def run_backtest(
    oad: OandaAdapter,
    symbol: str,
    start_date: str,
    end_date: str,
    initial_equity: float,
    risk_percent: float,
    debug_day: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    start_dt = to_utc_timestamp(start_date)
    end_dt = to_utc_timestamp(end_date)

    current_equity = initial_equity
    trades: List[Dict[str, object]] = []
    equity_points: List[Dict[str, object]] = [{"timestamp": start_dt, "equity": current_equity}]

    current_day = start_dt.normalize()
    end_day = end_dt.normalize()
    one_day = timedelta(days=1)

    while current_day <= end_day:
        day_start = current_day
        day_end = day_start + one_day
        strategy_cfg = copy.deepcopy(STRATEGY_CONFIG)
        targets = list(strategy_cfg.get("GeneralConfig", {}).get("TargetInstruments", []))
        if symbol not in targets:
            targets.append(symbol)
            strategy_cfg.setdefault("GeneralConfig", {})["TargetInstruments"] = targets
        generator = PowerLevelSignalGenerator(strategy_cfg)

        m15_start = day_start - timedelta(days=3)
        m15_end = day_end
        df_m15 = fetch_ohlc_chunked(oad, symbol, "M15", m15_start, m15_end, chunk_days=3)
        if df_m15.empty:
            if debug_day:
                print(f"[WARN] No M15 data for {day_start.date()} - skipping day")
            current_day += one_day
            continue

        try:
            generator.calculate_power_levels(df_m15)
        except AttributeError as exc:
            raise RuntimeError("PowerLevelSignalGenerator missing calculate_power_levels method") from exc

        m1_end = day_end + timedelta(hours=3)
        df_m1 = fetch_ohlc_chunked(oad, symbol, "M1", day_start, m1_end, chunk_days=1)
        if df_m1.empty:
            if debug_day:
                print(f"[WARN] No M1 data for {day_start.date()} - skipping day")
            current_day += one_day
            continue

        df_m1 = ensure_utc_index(df_m1)
        df_signal = df_m1[df_m1.index < day_end]

        seen_signals: set = set()
        signals_today: List[Dict[str, object]] = []

        for idx in range(len(df_signal)):
            df_slice = df_signal.iloc[: idx + 1]
            try:
                signal = generator.generate_signal(df_slice)
            except AttributeError as exc:
                raise RuntimeError("PowerLevelSignalGenerator missing generate_signal method") from exc

            if not signal:
                continue

            signal_ts = signal.get("timestamp") or df_slice.index[-1]
            try:
                signal_dt = to_utc_timestamp(signal_ts)
            except Exception:
                signal_dt = to_utc_timestamp(df_slice.index[-1])

            direction_key = signal.get("signal") or signal.get("direction")
            if isinstance(direction_key, str):
                direction_key = direction_key.lower()
            signal_key = (
                direction_key,
                signal_dt,
            )
            if signal_key in seen_signals:
                continue
            seen_signals.add(signal_key)
            signals_today.append(signal)

            trade_result = simulate_trade(df_m1, signal, symbol)
            if not trade_result or not trade_result.get("filled", False):
                continue

            entry_price = trade_result["entry_price"]
            stop_loss = trade_result["stop_loss"]
            units = calculate_position_size(
                current_equity,
                risk_percent,
                entry_price,
                stop_loss,
                symbol,
            )
            if units <= 0:
                continue

            pnl_cash = units * trade_result["pnl_price"]
            current_equity += pnl_cash

            trade_record = {
                "entry_time": trade_result["entry_time"].isoformat(),
                "exit_time": trade_result["exit_time"].isoformat(),
                "direction": trade_result["direction"],
                "entry_price": entry_price,
                "exit_price": trade_result["exit_price"],
                "stop_loss": stop_loss,
                "take_profit": trade_result["take_profit"],
                "pattern": signal.get("pattern") or signal.get("setup") or signal.get("context"),
                "outcome": trade_result["outcome"],
                "pnl_pips": trade_result["pnl_pips"],
                "r_multiple": trade_result["r_multiple"],
                "pnl_cash": pnl_cash,
                "equity": current_equity,
                "reason": trade_result["reason"],
                "units": units,
                "risk_pips": trade_result.get("risk_pips"),
            }
            trades.append(trade_record)
            equity_points.append({"timestamp": trade_result["exit_time"], "equity": current_equity})

        if debug_day:
            power_levels = getattr(generator, "power_levels", [])
            print(f"\n[DAY] Processing {day_start.date()}")
            print(f"  Power Levels: {len(power_levels)}")
            print(f"  M1 Bars: {len(df_signal)}")
            print(f"  Signals Found: {len(signals_today)}")
            for sig in signals_today:
                ts = sig.get("timestamp")
                try:
                    signal_dt = to_utc_timestamp(ts) if ts is not None else None
                except Exception:
                    signal_dt = None
                ts_display = signal_dt.isoformat() if isinstance(signal_dt, pd.Timestamp) else "unknown"
                print(
                    f"    {ts_display}: {sig.get('signal')} @ {sig.get('entry_price')} "
                    f"(SL: {sig.get('stop_loss')}, TP: {sig.get('take_profit')})"
                )

        current_day += one_day

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_points)
    if not equity_df.empty:
        equity_df.sort_values("timestamp", inplace=True)
        equity_df["timestamp"] = pd.to_datetime(equity_df["timestamp"], utc=True)

    return trades_df, equity_df


def calculate_metrics(trades_df: pd.DataFrame, initial_equity: float) -> Dict[str, object]:
    metrics = {
        "total_trades": 0,
        "wins": 0,
        "losses": 0,
        "win_rate": 0.0,
        "average_r": 0.0,
        "profit_factor": np.nan,
        "max_drawdown_pct": 0.0,
        "final_equity": initial_equity,
        "net_profit_pct": 0.0,
        "expectancy": 0.0,
    }

    if trades_df is None or trades_df.empty:
        return metrics

    df = trades_df.copy()
    df["pnl_cash"] = df["pnl_cash"].astype(float)
    df["r_multiple"] = df["r_multiple"].astype(float)

    metrics["total_trades"] = len(df)
    wins = df[df["pnl_cash"] > 0]
    losses = df[df["pnl_cash"] < 0]
    metrics["wins"] = len(wins)
    metrics["losses"] = len(losses)
    if len(df) > 0:
        metrics["win_rate"] = (len(wins) / len(df)) * 100.0
    metrics["average_r"] = df["r_multiple"].replace([np.inf, -np.inf], np.nan).mean(skipna=True)

    gross_wins = wins["pnl_cash"].sum() if not wins.empty else 0.0
    gross_losses = losses["pnl_cash"].sum() if not losses.empty else 0.0
    if gross_losses != 0:
        metrics["profit_factor"] = gross_wins / abs(gross_losses)
    else:
        metrics["profit_factor"] = np.nan

    final_equity = df["equity"].iloc[-1]
    metrics["final_equity"] = final_equity
    metrics["net_profit_pct"] = ((final_equity - initial_equity) / initial_equity) * 100.0
    metrics["expectancy"] = df["pnl_cash"].mean()

    equity_curve = [initial_equity] + df["equity"].tolist()
    equity_curve = pd.Series(equity_curve)
    running_max = equity_curve.cummax()
    drawdowns = (equity_curve - running_max) / running_max
    metrics["max_drawdown_pct"] = abs(drawdowns.min()) * 100.0

    return metrics


def print_summary(symbol: str, start: str, end: str, initial_equity: float, metrics: Dict[str, object]) -> None:
    print("=== Power Level Strategy Backtest ===")
    print(f"Symbol: {symbol}")
    print(f"Period: {start} → {end}")
    print(f"Starting Equity: ${initial_equity:,.2f}\n")
    print("Performance Summary:")
    print(f"Total Trades       : {metrics['total_trades']}")
    print(f"Wins              : {metrics['wins']}")
    print(f"Losses            : {metrics['losses']}")
    print(f"Win Rate %        : {metrics['win_rate']:.2f}")
    print(f"Average R         : {metrics['average_r']:.2f}")
    profit_factor = metrics.get("profit_factor")
    if profit_factor is None or pd.isna(profit_factor):
        print("Profit Factor     : n/a")
    else:
        print(f"Profit Factor     : {profit_factor:.2f}")
    print(f"Max Drawdown %    : {metrics['max_drawdown_pct']:.2f}")
    print(f"Final Equity      : ${metrics['final_equity']:,.2f}")
    print(f"Net Profit %      : {metrics['net_profit_pct']:.2f}")
    print(f"Expectancy        : ${metrics['expectancy']:,.2f}")


def main() -> None:
    args = parse_args()

    output_dir = os.path.abspath(args.out)
    os.makedirs(output_dir, exist_ok=True)

    oad = OandaAdapter()

    trades_df, equity_df = run_backtest(
        oad=oad,
        symbol=args.symbol,
        start_date=args.start,
        end_date=args.end,
        initial_equity=args.equity,
        risk_percent=args.risk,
        debug_day=args.debug_day,
    )

    metrics = calculate_metrics(trades_df, args.equity)

    trades_path = os.path.join(
        output_dir,
        f"trades_{args.symbol}_{args.start}_{args.end}.csv",
    )
    equity_path = os.path.join(
        output_dir,
        f"equity_{args.symbol}_{args.start}_{args.end}.csv",
    )

    if not trades_df.empty:
        trades_df.to_csv(trades_path, index=False)
    else:
        pd.DataFrame(columns=[
            "entry_time",
            "exit_time",
            "direction",
            "entry_price",
            "exit_price",
            "stop_loss",
            "take_profit",
            "pattern",
            "outcome",
            "pnl_pips",
            "r_multiple",
            "pnl_cash",
            "equity",
            "reason",
            "units",
            "risk_pips",
        ]).to_csv(trades_path, index=False)

    if not equity_df.empty:
        equity_df.to_csv(equity_path, index=False)
    else:
        try:
            fallback_ts = to_utc_timestamp(args.start)
        except Exception:
            fallback_ts = pd.Timestamp.utcnow().tz_localize("UTC")
        pd.DataFrame([[fallback_ts, args.equity]], columns=["timestamp", "equity"]).to_csv(
            equity_path, index=False
        )

    print_summary(args.symbol, args.start, args.end, args.equity, metrics)


if __name__ == "__main__":
    main()

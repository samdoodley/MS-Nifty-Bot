"""
Focused tests for the Kite MARKET-order / emergency stop-exit fix.

Covers:
  - LIMIT orders never receive unsupported `market_protection`.
  - MARKET order args match the installed KiteConnect SDK (5.0.1) signature
    (no market_protection kwarg -> no local TypeError).
  - STOP_LOSS_TOUCH and SL_MISSING_BREACHED_IMMEDIATE emergency exits fall
    back to a marketable LIMIT SELL (SELL below LTP, tick-rounded, correct qty).
  - Rejected MARKET fallback price direction and tick rounding.
  - Pending/partial fills do not cause duplicate exits or over-selling.
"""

from __future__ import annotations

import unittest
from datetime import datetime

from kite_api import KiteAPI
from order_manager import OrderManager
from utils import OptionContract, Position, PositionState, TradeSide


def _make_contract(symbol: str = "NIFTY2710525100PE") -> OptionContract:
    return OptionContract(
        tradingsymbol=symbol,
        strike=25100,
        option_type="PE",
        expiry="2027-01-05",
        instrument_token=12345,
        lot_size=50,
    )


def _make_position(symbol: str = "NIFTY2710525100PE", quantity: int = 130) -> Position:
    return Position(
        contract=_make_contract(symbol),
        side=TradeSide.LONG,
        entry_price=100.0,
        quantity=quantity,
        stop_loss=95.0,
        target=120.0,
        entry_time=datetime.now(),
        was_ever_filled=True,
    )


class FakeRawKite:
    """Mimics the real KiteConnect.place_order signature (no market_protection)."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def place_order(
        self,
        variety,
        exchange,
        tradingsymbol,
        transaction_type,
        quantity,
        product,
        order_type,
        price,
        validity,
        disclosed_quantity,
        trigger_price,
        tag,
    ):
        self.calls.append({
            "variety": variety, "exchange": exchange, "tradingsymbol": tradingsymbol,
            "transaction_type": transaction_type, "quantity": quantity,
            "product": product, "order_type": order_type, "price": price,
            "trigger_price": trigger_price, "validity": validity,
            "disclosed_quantity": disclosed_quantity, "tag": tag,
        })
        return {"data": {"orderid": "O1"}}


class FakeKite:
    """Duck-typed broker wrapper used by OrderManager tests."""

    def __init__(self, ltp: float = 100.0, broker_qty: int = 130,
                 market_reject: bool = True, status: str = "OPEN",
                 filled_qty: int = 0, open_orders: list | None = None) -> None:
        self.ltp = ltp
        self.broker_qty = broker_qty
        self.market_reject = market_reject
        self.status = status
        self.filled_qty = filled_qty
        self.open_orders = open_orders or []
        self.placed: list[dict] = []

    def place_order(self, **kwargs) -> str:
        self.placed.append(kwargs)
        if kwargs.get("order_type") == "MARKET" and self.market_reject:
            raise RuntimeError("Market orders without market protection are not allowed via API.")
        return f"ORD{len(self.placed)}"

    def cancel_order(self, variety, order_id) -> None:
        return None

    def order_history(self, order_id):
        return [{"status": self.status, "filled_quantity": self.filled_qty,
                 "average_price": self.ltp}]

    def positions(self):
        return {"net": [{"tradingsymbol": "NIFTY2710525100PE", "quantity": self.broker_qty}]}

    def orders(self):
        return self.open_orders

    def instruments(self, exchange=None):
        return []


def _make_mgr(fake_kite: FakeKite, ltp: float = 100.0) -> OrderManager:
    return OrderManager(fake_kite, lambda _symbol: ltp)


class TestKiteApiSdkCompatibility(unittest.TestCase):
    def _wrapper(self, fake_raw: FakeRawKite) -> KiteAPI:
        api = KiteAPI.__new__(KiteAPI)
        api.kite = fake_raw
        api._paper_mode = False
        return api

    def test_limit_and_market_do_not_send_market_protection(self):
        fake_raw = FakeRawKite()
        api = self._wrapper(fake_raw)

        # LIMIT exit order
        api.place_order(
            tradingsymbol="NIFTY2710525100PE", exchange="NFO",
            transaction_type="SELL", quantity=130, product="MIS",
            order_type="LIMIT", price=98.0, trigger_price=0.0,
        )
        # MARKET emergency exit
        api.place_order(
            tradingsymbol="NIFTY2710525100PE", exchange="NFO",
            transaction_type="SELL", quantity=130, product="MIS",
            order_type="MARKET", price=0.0, trigger_price=0.0,
        )

        for call in fake_raw.calls:
            self.assertNotIn("market_protection", call)
            self.assertNotIn("marketprotection", call)
        # LIMIT keeps its price; MARKET is sent at 0.0
        limit_call = next(c for c in fake_raw.calls if c["order_type"] == "LIMIT")
        market_call = next(c for c in fake_raw.calls if c["order_type"] == "MARKET")
        self.assertEqual(limit_call["price"], 98.0)
        self.assertEqual(market_call["price"], 0.0)


class TestMarketableSellFallback(unittest.TestCase):
    def test_price_direction_and_tick_rounding(self):
        mgr = _make_mgr(FakeKite(), ltp=100.0)
        # 2% below LTP -> 98.00, a marketable SELL (below LTP)
        self.assertEqual(mgr._marketable_sell_limit_price(100.0, 0.02, 0.05), 98.0)
        # zero buffer -> must step BELOW LTP (never LTP+buffer)
        price = mgr._marketable_sell_limit_price(100.0, 0.0, 0.05)
        self.assertLess(price, 100.0)
        # tick rounding: result is a multiple of the tick
        price2 = mgr._marketable_sell_limit_price(100.03, 0.02, 0.05)
        self.assertAlmostEqual(price2 / 0.05, round(price2 / 0.05))
        self.assertLess(price2, 100.03)
        # price limits clamp
        clamped = mgr._marketable_sell_limit_price(100.0, 0.5, 0.05, price_limits=(90.0, 110.0))
        self.assertEqual(clamped, 90.0)

    def test_remaining_qty_respects_partial_and_broker(self):
        from config import CONFIG, TradingMode
        # CONFIG is a frozen dataclass; bypass to force the live broker-qty path.
        old_mode = CONFIG.mode
        object.__setattr__(CONFIG, "mode", TradingMode.LIVE)
        try:
            mgr = _make_mgr(FakeKite(), ltp=100.0)
            pos = _make_position(quantity=130)
            pos.exit_filled_quantity = 30
            # live: broker holds 100 -> sell min(remaining 100, broker 100) = 100
            self.assertEqual(mgr._remaining_exit_qty(pos, 100), 100)
            # broker 0 -> nothing left
            self.assertEqual(mgr._remaining_exit_qty(pos, 0), 0)
            # broker error (-1) -> trust local remaining
            self.assertEqual(mgr._remaining_exit_qty(pos, -1), 100)
        finally:
            object.__setattr__(CONFIG, "mode", old_mode)

    def test_duplicate_exit_not_placed_when_already_pending_closed(self):
        fake = FakeKite(ltp=100.0, broker_qty=0, status="COMPLETE", filled_qty=130, open_orders=[])
        mgr = _make_mgr(fake, ltp=100.0)
        pos = _make_position(quantity=130)
        pos.state = PositionState.EXIT_LIMIT_PLACED
        pos.exit_order_id = "X"
        pos.exit_remaining_quantity = 130
        mgr._fire_market_exit("NIFTY2710525100PE", pos, "STOP_LOSS_TOUCH")
        # reconcile should have marked CLOSED and finalized; no new order placed
        self.assertEqual(len(fake.placed), 0)


class TestEmergencyExitFallback(unittest.TestCase):
    def _run_emergency(self, reason: str, fake: FakeKite, quantity: int = 130):
        mgr = _make_mgr(fake, ltp=fake.ltp)
        pos = _make_position(quantity=quantity)
        pos.state = PositionState.OPEN
        mgr._fire_market_exit("NIFTY2710525100PE", pos, reason)
        return pos

    def test_stop_loss_touch_uses_marketable_limit_sell(self):
        fake = FakeKite(ltp=100.0, broker_qty=130, market_reject=True)
        pos = self._run_emergency("STOP_LOSS_TOUCH", fake)
        limits = [c for c in fake.placed if c.get("order_type") == "LIMIT"]
        self.assertEqual(len(limits), 1)
        order = limits[0]
        self.assertEqual(order["transaction_type"], "SELL")
        self.assertEqual(order["quantity"], 130)
        self.assertLess(order["price"], 100.0)  # marketable sell below LTP
        self.assertEqual(order["price"], 98.0)  # 100 * (1 - 0.02)
        self.assertEqual(pos.state, PositionState.EXIT_LIMIT_PLACED)
        self.assertTrue(pos.exit_market_fallback_used)
        # no duplicate MARKET order placed
        self.assertEqual(len([c for c in fake.placed if c.get("order_type") == "MARKET"]), 1)

    def test_sl_missing_breached_immediate_uses_limit_sell(self):
        fake = FakeKite(ltp=100.0, broker_qty=130, market_reject=True)
        pos = self._run_emergency("SL_MISSING_BREACHED_IMMEDIATE", fake)
        limits = [c for c in fake.placed if c.get("order_type") == "LIMIT"]
        self.assertEqual(len(limits), 1)
        self.assertEqual(limits[0]["transaction_type"], "SELL")
        self.assertEqual(limits[0]["quantity"], 130)
        self.assertLess(limits[0]["price"], 100.0)

    def test_stop_loss_touch_via_cancel_sl_and_market_exit(self):
        fake = FakeKite(ltp=100.0, broker_qty=130, market_reject=True, status="CANCELLED")
        mgr = _make_mgr(fake, ltp=fake.ltp)
        pos = _make_position(quantity=130)
        pos.state = PositionState.OPEN
        pos.sl_order_id = "SL1"
        mgr._cancel_sl_and_market_exit("NIFTY2710525100PE", pos, "STOP_LOSS_TOUCH")
        limits = [c for c in fake.placed if c.get("order_type") == "LIMIT"]
        self.assertEqual(len(limits), 1)
        self.assertEqual(limits[0]["transaction_type"], "SELL")
        self.assertEqual(limits[0]["quantity"], 130)
        self.assertLess(limits[0]["price"], 100.0)

    def test_partial_fill_fallback_sells_only_remaining(self):
        # 90 of 130 already filled; only 40 remain to exit.
        fake = FakeKite(ltp=100.0, broker_qty=40, market_reject=True)
        mgr = _make_mgr(fake, ltp=fake.ltp)
        pos = _make_position(quantity=130)
        pos.state = PositionState.OPEN
        pos.exit_order_id = None
        pos.exit_filled_quantity = 90
        pos.exit_remaining_quantity = 40
        mgr._execute_market_fallback("NIFTY2710525100PE", pos, "LIMIT_TIMEOUT")
        limits = [c for c in fake.placed if c.get("order_type") == "LIMIT"]
        self.assertEqual(len(limits), 1)
        self.assertEqual(limits[0]["quantity"], 40)  # not the full 130
        self.assertEqual(limits[0]["transaction_type"], "SELL")
        self.assertLess(limits[0]["price"], 100.0)


if __name__ == "__main__":
    unittest.main()
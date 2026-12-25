"""Explicit financial scenarios. Supply values on the same currency and share basis."""

from __future__ import annotations

from math import isfinite

import numpy as np


def _number(value, name, *, positive=False):
    # Fixed-width NumPy arithmetic can wrap before the result is promoted.
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def owner_earnings(
    net_income: float, depreciation: float, capex: float, working_capital_change: float
) -> float:
    """Owner earnings, with capital expenditure quoted as a positive outflow."""
    net_income = _number(net_income, "net_income")
    depreciation = _number(depreciation, "depreciation")
    capex = _number(capex, "capex")
    working_capital_change = _number(working_capital_change, "working_capital_change")
    if capex < 0:
        raise ValueError("Provide nonnegative capital expenditure")
    return net_income + depreciation - capex - working_capital_change


def ev_ebitda_equity(ebitda: float, multiple: float, net_debt: float) -> float:
    """Equity value for an explicit multiple and net debt assumption."""
    ebitda = _number(ebitda, "ebitda", positive=True)
    multiple = _number(multiple, "multiple", positive=True)
    net_debt = _number(net_debt, "net_debt")
    return multiple * ebitda - net_debt


def residual_income_value(
    book_value: float, residual_income: float, cost_of_equity: float, growth: float = 0.0
) -> float:
    """Book value plus a growing perpetuity of next-period residual earnings."""
    book_value = _number(book_value, "book_value")
    residual_income = _number(residual_income, "residual_income")
    cost_of_equity = _number(cost_of_equity, "cost_of_equity")
    growth = _number(growth, "growth")
    if cost_of_equity <= growth:
        raise ValueError("Provide a cost of equity above growth")
    return book_value + residual_income / (cost_of_equity - growth)


def dcf_intrinsic_value(
    free_cash_flow: float,
    growth_rate: float = 0.05,
    discount_rate: float = 0.10,
    terminal_growth: float = 0.02,
    years: int = 5,
) -> float:
    """Compute a simplified DCF intrinsic value."""
    if isinstance(years, bool) or not isinstance(years, int) or years < 1:
        raise ValueError("years must be a positive integer")
    free_cash_flow = _number(free_cash_flow, "free_cash_flow")
    growth_rate = _number(growth_rate, "growth_rate")
    discount_rate = _number(discount_rate, "discount_rate")
    terminal_growth = _number(terminal_growth, "terminal_growth")
    if discount_rate <= -1:
        raise ValueError("Provide a discount rate above -1")
    if discount_rate <= terminal_growth:
        raise ValueError("discount_rate must be greater than terminal_growth")
    value = 0.0
    fcf = free_cash_flow
    for year in range(1, years + 1):
        fcf *= 1 + growth_rate
        value += fcf / ((1 + discount_rate) ** year)
    terminal = (fcf * (1 + terminal_growth)) / (discount_rate - terminal_growth)
    value += terminal / ((1 + discount_rate) ** years)
    return value


def valuation_signal(
    current_price: float, intrinsic_value: float, margin_threshold: float = 0.15
) -> str:
    """Classify the fractional gap using positive prices, value and margin.

    A nonpositive intrinsic value has no usable relative margin of safety.
    """
    current_price = _number(current_price, "current_price", positive=True)
    intrinsic_value = _number(intrinsic_value, "intrinsic_value", positive=True)
    margin_threshold = _number(margin_threshold, "margin_threshold", positive=True)
    gap = (intrinsic_value - current_price) / intrinsic_value
    if gap >= margin_threshold:
        return "bullish"
    if gap <= -margin_threshold:
        return "bearish"
    return "neutral"

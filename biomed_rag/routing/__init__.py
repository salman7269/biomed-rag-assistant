"""Choosing which model answers a given question.

A deployment that sends every question to its most capable model pays for capability it
rarely needs. One that sends every question to its cheapest produces poor synthesis on
the questions that matter. Routing picks per question, and falls back when a provider is
unavailable so one provider's outage is not the product's outage.
"""

from .policy import Route, RoutingPolicy, classify
from .router import ModelRouter, RoutingError

__all__ = ["ModelRouter", "Route", "RoutingError", "RoutingPolicy", "classify"]

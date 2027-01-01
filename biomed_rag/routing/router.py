"""The router: pick a model, try it, fall back, and never exceed the tenant's ceiling."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import Settings
from ..generation import Answer
from ..records import Hit
from .policy import Route, RoutingPolicy, classify


class RoutingError(RuntimeError):
    """Every tier failed, so there is no answer to return."""


@dataclass
class Attempt:
    """One tier that was tried, and what happened."""

    tier: str
    answerer: str
    ok: bool
    detail: str = ""


@dataclass
class ModelRouter:
    """Routes a question to a tier, with fallback and a per-answer cost ceiling.

    The router owns no provider code. It is handed a factory that turns an answerer name
    into an answerer, so the same routing logic covers every provider the project
    supports and any added later.
    """

    settings: Settings
    build: object  # callable: (Settings) -> answerer
    policy: RoutingPolicy = field(default_factory=RoutingPolicy)
    #: Pin every question to one answerer, ignoring the policy. Set per tenant.
    pinned: str | None = None
    attempts: list[Attempt] = field(default_factory=list)

    def _answerer(self, name: str):  # noqa: ANN202
        return self.build(self.settings.model_copy(update={"answerer": name}))

    def route(self, question: str, hits: list[Hit]) -> Route:
        if self.pinned:
            return Route("pinned", self.pinned, "this tenant is pinned to one model")
        return classify(question, hits, self.policy)

    def answer(self, question: str, hits: list[Hit]) -> tuple[Answer, Route]:
        """Answer with the routed tier, falling back in order if a provider fails.

        A provider failure is an availability problem, not a reason to return nothing:
        the last fallback is extractive, which quotes the retrieved passages and cannot
        fail for want of a provider. Callers are told which tier actually answered, so a
        degraded answer is never passed off as the one that was asked for.
        """
        self.attempts = []
        chosen = self.route(question, hits)

        order = [chosen.answerer]
        for tier in self.policy.fallback_order:
            candidate = self.policy.tiers.get(tier)
            if candidate and candidate not in order:
                order.append(candidate)

        last: Exception | None = None
        for name in order:
            try:
                answer = self._answerer(name).answer(question, hits)
            except Exception as exc:  # noqa: BLE001 - any provider failure is a fallback
                last = exc
                self.attempts.append(
                    Attempt(chosen.tier, name, ok=False, detail=f"{type(exc).__name__}: {exc}")
                )
                continue
            self.attempts.append(Attempt(chosen.tier, name, ok=True))
            served = (
                chosen
                if name == chosen.answerer
                else Route(
                    chosen.tier,
                    name,
                    f"{chosen.reason}; served by {name} after {chosen.answerer} failed",
                )
            )
            return answer, served

        raise RoutingError(f"Every answerer failed for this question. Last error: {last}") from last

    def explain(self) -> list[dict]:
        """What was tried, for the operator. Safe to log: it carries no answer text."""
        return [
            {"tier": a.tier, "answerer": a.answerer, "ok": a.ok, "detail": a.detail}
            for a in self.attempts
        ]

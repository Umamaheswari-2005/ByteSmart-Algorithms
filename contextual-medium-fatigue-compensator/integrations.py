"""Fail-closed contracts for institution-owned identity, history, and content services.

Implementations must be provided by the deployment environment. The local project
intentionally contains no production connector or fabricated institutional records.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Mapping
from typing import Protocol, Sequence


class IntegrationUnavailable(RuntimeError):
    """Raised when a required authoritative service is not configured or healthy."""


@dataclass(frozen=True)
class Principal:
    tenant_id: str
    learner_id: str
    scopes: frozenset[str]


@dataclass(frozen=True)
class SessionEvent:
    tenant_id: str
    learner_id: str
    event_id: str
    occurred_at: datetime
    values: Mapping[str, object]
    # Required by the production event contract. The default keeps construction
    # source-compatible for old adapters while validation fails closed.
    session_id: str = ""


@dataclass(frozen=True)
class AlternativeContent:
    content_id: str
    tenant_id: str
    medium: str
    objective_ids: frozenset[str]
    available: bool
    accessible: bool
    authorized: bool
    content_version: str


class IdentityProvider(Protocol):
    def authenticate(self, credential: str) -> Principal: ...


class HistoryProvider(Protocol):
    def get_events(self, principal: Principal, before: datetime, limit: int) -> Sequence[SessionEvent]: ...


class ContentProvider(Protocol):
    def alternatives(
        self, principal: Principal, objective_ids: frozenset[str], current_medium: str
    ) -> Sequence[AlternativeContent]: ...


def validate_history(
    events: Sequence[SessionEvent], principal: Principal, prediction_time: datetime, max_age_seconds: int
) -> list[SessionEvent]:
    """Validate authoritative event identity and the prediction-time boundary.

    Provider order is preserved and must be nondecreasing by UTC event time.
    Equal timestamps are allowed because event IDs provide deterministic identity;
    callers that aggregate events must apply an additional stable event-ID ordering.
    """
    if prediction_time.tzinfo is None or prediction_time.utcoffset() is None:
        raise ValueError("prediction_time must be timezone-aware")
    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be a positive integer")
    if not isinstance(principal.tenant_id, str) or not principal.tenant_id.strip():
        raise ValueError("authenticated principal is missing tenant identity")
    if not isinstance(principal.learner_id, str) or not principal.learner_id.strip():
        raise ValueError("authenticated principal is missing learner identity")
    if isinstance(events, (str, bytes)) or not isinstance(events, Sequence):
        raise ValueError("history provider response must be a sequence of events")
    cutoff = prediction_time.astimezone(timezone.utc)
    seen: set[str] = set()
    validated: list[SessionEvent] = []
    previous_time: datetime | None = None
    for event in events:
        if not isinstance(event, SessionEvent):
            raise ValueError("history provider returned a malformed event")
        if event.tenant_id != principal.tenant_id or event.learner_id != principal.learner_id:
            raise ValueError("history event identity does not match authenticated principal")
        if not isinstance(event.session_id, str) or not event.session_id.strip():
            raise ValueError("history event is missing session identity")
        if not isinstance(event.event_id, str) or not event.event_id.strip() or event.event_id in seen:
            raise ValueError("history contains missing or duplicate event IDs")
        if not isinstance(event.values, Mapping):
            raise ValueError("history event values must be a mapping")
        if not isinstance(event.occurred_at, datetime):
            raise ValueError("history event timestamp must be a datetime")
        if event.occurred_at.tzinfo is None or event.occurred_at.utcoffset() is None:
            raise ValueError("history event timestamps must be timezone-aware")
        occurred = event.occurred_at.astimezone(timezone.utc)
        if occurred > cutoff:
            raise ValueError("history event occurs after prediction cutoff")
        if (cutoff - occurred).total_seconds() > max_age_seconds:
            raise ValueError("history event is stale")
        if previous_time is not None and occurred < previous_time:
            raise ValueError("history events are not deterministically ordered")
        seen.add(event.event_id)
        previous_time = occurred
        validated.append(event)
    return validated


def eligible_alternatives(
    content: Sequence[AlternativeContent], principal: Principal, objective_ids: frozenset[str], current_medium: str
) -> list[AlternativeContent]:
    """Keep only provider-verified, authorized, accessible, objective-matched alternatives."""
    result = []
    seen_ids = set()
    for item in content:
        if not item.content_id or item.content_id in seen_ids:
            raise ValueError("content provider returned missing or duplicate content IDs")
        if item.tenant_id != principal.tenant_id:
            raise ValueError("content provider returned content outside the authenticated tenant")
        seen_ids.add(item.content_id)
        if item.medium == current_medium or not item.available or not item.authorized or not item.accessible:
            continue
        if not objective_ids or not objective_ids.issubset(item.objective_ids):
            continue
        result.append(item)
    return result

"""Fail-closed contracts for institution-owned identity, history, and content services.

Implementations must be provided by the deployment environment. The local project
intentionally contains no production connector or fabricated institutional records.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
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
    values: dict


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
    """Reject cross-tenant, future, duplicate, stale, or unordered history."""
    if prediction_time.tzinfo is None or prediction_time.utcoffset() is None:
        raise ValueError("prediction_time must be timezone-aware")
    cutoff = prediction_time.astimezone(timezone.utc)
    seen: set[str] = set()
    validated: list[SessionEvent] = []
    previous_time: datetime | None = None
    for event in events:
        if event.tenant_id != principal.tenant_id or event.learner_id != principal.learner_id:
            raise ValueError("history event identity does not match authenticated principal")
        if not event.event_id or event.event_id in seen:
            raise ValueError("history contains missing or duplicate event IDs")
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

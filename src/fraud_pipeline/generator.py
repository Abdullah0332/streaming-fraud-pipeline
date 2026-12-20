"""Synthetic payment events with injected fraud patterns. Nothing here is real data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fraud_pipeline.events import PaymentEvent

COUNTRIES = ("DE", "FR", "NL", "ES", "IT", "PL", "AT", "GB", "US", "TR")
_HOME_WEIGHTS = np.array([0.40, 0.12, 0.10, 0.08, 0.08, 0.07, 0.06, 0.04, 0.03, 0.02])
PATTERNS = ("card_testing", "takeover", "stealth")
_PATTERN_WEIGHTS = (0.4, 0.4, 0.2)

DAY = 86400.0
DEFAULT_START_TS = 1767225600.0  # 2026-01-01T00:00:00Z, fixed so runs are reproducible


@dataclass(frozen=True)
class GeneratorConfig:
    n_cards: int = 3000
    duration_days: float = 21.0
    seed: int = 7
    start_ts: float = DEFAULT_START_TS
    n_merchants: int = 800
    compromised_fraction: float = 0.06


@dataclass(frozen=True, slots=True)
class LabelledEvent:
    event: PaymentEvent
    is_fraud: bool
    pattern: str


def generate(config: GeneratorConfig) -> list[LabelledEvent]:
    """Return all events of the simulation, sorted by event time."""
    rng = np.random.default_rng(config.seed)
    duration = config.duration_days * DAY
    # (offset seconds, card index, amount, merchant index, country, pattern)
    rows: list[tuple[float, int, float, int, str, str]] = []

    for card in range(config.n_cards):
        home = COUNTRIES[rng.choice(len(COUNTRIES), p=_HOME_WEIGHTS)]
        abroad = [c for c in COUNTRIES if c != home]
        log_mean = rng.normal(3.2, 0.5)  # median spend around 25 currency units
        log_sigma = 0.5
        favourites = rng.integers(0, config.n_merchants, size=rng.integers(4, 12))

        def random_merchants(n: int) -> np.ndarray:
            return rng.integers(0, config.n_merchants, size=n)

        n = rng.poisson(rng.gamma(2.0, 1.5) * config.duration_days)
        times = rng.uniform(0, duration, size=n)
        burst_starts = times[rng.random(n) < 0.05]
        bursts = [t + rng.uniform(20, 600, size=rng.integers(2, 5)) for t in burst_starts]
        times = np.concatenate([times, *bursts])
        n = len(times)

        merchants = np.where(rng.random(n) < 0.8, rng.choice(favourites, size=n), random_merchants(n))
        amounts = rng.lognormal(log_mean, log_sigma, size=n)
        amounts = np.where(rng.random(n) < 0.02, amounts * rng.uniform(3, 8, size=n), amounts)
        travelling = rng.random(n) < 0.03
        for i in range(n):
            country = abroad[rng.integers(len(abroad))] if travelling[i] else home
            rows.append((times[i], card, amounts[i], int(merchants[i]), country, "legit"))

        if rng.random() >= config.compromised_fraction:
            continue
        pattern = PATTERNS[rng.choice(len(PATTERNS), p=_PATTERN_WEIGHTS)]
        start = rng.uniform(0.1 * duration, duration)
        if pattern == "card_testing":
            k = int(rng.integers(8, 21))
            gaps = rng.exponential(20.0, size=k)
            amounts = rng.uniform(0.5, 5.0, size=k)
            country = COUNTRIES[rng.integers(len(COUNTRIES))]
        elif pattern == "takeover":
            k = int(rng.integers(2, 7))
            gaps = rng.exponential(20 * 60.0, size=k)
            amounts = rng.lognormal(log_mean, log_sigma, size=k) * rng.uniform(3, 10, size=k)
            country = abroad[rng.integers(len(abroad))] if rng.random() < 0.7 else home
        else:
            k = int(rng.integers(1, 3))
            gaps = rng.exponential(6 * 3600.0, size=k)
            amounts = rng.lognormal(log_mean, log_sigma, size=k)
            country = home
        times = start + np.cumsum(gaps)
        merchants = random_merchants(k)
        for i in range(k):
            rows.append((times[i], card, amounts[i], int(merchants[i]), country, pattern))

    rows = [row for row in rows if row[0] < duration]
    rows.sort(key=lambda row: row[0])

    return [
        LabelledEvent(
            event=PaymentEvent(
                event_id=f"evt-{index:09d}",
                card_id=f"card-{card:06d}",
                ts=round(config.start_ts + offset, 3),
                amount=max(0.01, round(float(amount), 2)),
                merchant_id=f"m-{merchant:04d}",
                country=country,
            ),
            is_fraud=pattern != "legit",
            pattern=pattern,
        )
        for index, (offset, card, amount, merchant, country, pattern) in enumerate(rows)
    ]

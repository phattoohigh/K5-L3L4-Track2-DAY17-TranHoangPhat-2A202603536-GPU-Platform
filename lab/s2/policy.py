"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on estimated arrival rate plus backlog drain, with cold-start-aware hysteresis."""
    cap = max(obs.capacity, 1e-6)
    current = obs.ready + obs.starting

    prev_t = mem.get("prev_t")
    prev_w = mem.get("prev_w", 0)
    if prev_t is not None and obs.t > prev_t:
        dt = obs.t - prev_t
        dq_dt = (obs.waiting - prev_w) / dt
    else:
        dq_dt = 0.0
    mem["prev_t"] = obs.t
    mem["prev_w"] = obs.waiting

    # Estimated arrival rate: tasks served in the last second plus net queue growth rate.
    lam_est = max(0.0, obs.running + dq_dt)

    if obs.waiting > 0:
        # Drain queued tasks quickly to avoid SLO (>2s) wait penalty while covering ongoing arrivals.
        drain_horizon = max(2.0, min(float(DECIDE_EVERY), 2.0 + 0.1 * obs.cold_s))
        demand_rate = max(lam_est, float(obs.running)) + obs.waiting / drain_horizon
        raw_desired = math.ceil(demand_rate / cap)
    else:
        # Target ~85% utilization when queue is empty to absorb minor arrival jitter.
        raw_desired = math.ceil(obs.running / (cap * 0.85)) if obs.running > 0 else MIN_WORKERS

    desired = max(MIN_WORKERS, min(MAX_WORKERS, raw_desired))

    # Scale-down hysteresis: keep recent peak briefly to avoid thrashing through cold starts.
    cooldown = max(float(DECIDE_EVERY), min(20.0, obs.cold_s * 0.5))
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= cooldown]
    if desired < current:
        desired = max(d for _, d in hist)
    return max(MIN_WORKERS, min(MAX_WORKERS, desired))


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}

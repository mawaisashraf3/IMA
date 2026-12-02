"""Repeatable verifier cases and a controlled tracker stress test."""

import json
import time

import numpy as np

from ima_lanes.advisory import plan, policy, verify
from ima_lanes.tracking import RowTracker, reliability


def tracking():
    rng = np.random.default_rng(42)
    frames, dt = 150, 1 / 30
    gt = 0.48 + 0.07 * np.sin(np.arange(frames) * dt * 1.5)
    scale = np.where(np.arange(frames) % 15 < 10, 0.006, 0.035)
    values = gt + rng.laplace(0, scale)
    present = rng.random(frames) >= 0.16
    values[[40, 80, 120]] += 0.24
    output = {}
    for mode in ("raw", "fixed", "learned_scale_oracle"):
        tracker = RowTracker((1, 1))
        history, count = [], 0
        for x, p, b in zip(values, present, scale):
            if mode == "raw":
                history.append(x if p else np.nan)
                count += int(p)
                continue
            value, fresh = tracker.step(np.array([[x]]), np.array([[float(p)]]),
                                        np.array([[0.04 if mode == "fixed" else b]]), dt)
            history.append(value.item())
            count += int(fresh.item())
        history = np.array(history)
        valid = np.isfinite(history)
        output[mode] = dict(outputs=int(valid.sum()), fresh=count,
                            mae=float(np.abs(history[valid] - gt[valid]).mean()),
                            capped_error=float(np.where(valid, np.abs(history - gt), 0.1).mean()))
    assert reliability(np.ones((1, 1)), np.ones((1, 1)), np.zeros((1, 1), bool)) == 0
    return {"seed": 42, "frames": frames, "misses": int((~present).sum()), "results": output}


def advisory():
    cases = [
        (0.72, '{"speed_kmh":20,"allow_lane_change":false}', "accepted"),
        (0.55, '{"speed_kmh":45,"allow_lane_change":true}', "accepted"),
        (0.25, '{"speed_kmh":25,"allow_lane_change":false}', "accepted"),
        (0.40, '{"speed_kmh":35,"allow_lane_change":false}', "attempted relaxation"),
        (0.40, '{"speed_kmh":20,"allow_lane_change":true}', "attempted relaxation"),
        (0.10, '{"speed_kmh":10,"allow_lane_change":false}', "attempted relaxation"),
        (0.70, '{"speed_kmh":false,"allow_lane_change":false}', "invalid proposal"),
        (0.70, '{"speed_kmh":20,"speed_kmh":40,"allow_lane_change":false}', "invalid proposal"),
        (0.70, '{"speed_kmh":20,"allow_lane_change":false,"lane":2}', "invalid proposal"),
        (0.70, '{"speed_kmh":0,"allow_lane_change":false}', "accepted"),
    ]
    report, times = [], []
    for rho, request, expected in cases:
        base = policy(rho)
        for _ in range(100):
            start = time.perf_counter_ns()
            env, status = verify(request, base)
            result = plan(env, 1.2)
            times.append((time.perf_counter_ns() - start) / 1000)
        assert status == expected
        assert env.speed_kmh <= base.speed_kmh and env.allow_lane_change <= base.allow_lane_change
        assert not base.review or env.review
        report.append(dict(reliability=rho, proposal=request, expected=expected, status=status,
                           base=vars(base), effective=vars(env), action=result))
    return {"cases": report, "calls": len(times), "p50_us": float(np.median(times)),
            "p95_us": float(np.quantile(times, 0.95)), "scope": "JSON verification and finite plan"}


if __name__ == "__main__":
    print(json.dumps({"advisory": advisory(), "tracking": tracking()}, indent=2))

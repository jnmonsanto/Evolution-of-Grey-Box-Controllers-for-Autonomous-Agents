"""Combine the independently trained policies' sequential summaries for one condition."""

import statistics

from .sequential import OUTCOMES, summarize

SCHEMA = "drl_baseline.meng_seed_aggregate/1"
# Everything that must be identical for the policies to have faced the same evaluation.
SHARED = ("manifest_sha256", "manifest_id", "manifest_file_sha256", "split", "environment",
          "trace_scope", "compatibility", "replay_receipt_file_sha256")
SEGMENT_MEANS = ("time_s", "path_length_m", "average_speed_m_s")


def _spread(values):
    """Mean and sample standard deviation over the policies that have a value."""
    # When no policy succeeded the mean is undefined. A sample standard deviation needs at least two
    # contributing seeds.
    values = [value for value in values if value is not None]
    return {"n": len(values),
            "mean": statistics.fmean(values) if values else None,
            "sd": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values, default=None), "max": max(values, default=None)}


def aggregate_seeds(summaries, seeds):
    """One row per policy seed, then statistics across seeds; targets are not replicates."""
    if len(summaries) != len(seeds):
        raise ValueError(f"Expected {len(seeds)} summaries, one per seed")
    first, rows = summaries[0], {}
    for summary in summaries:
        policy = summary.get("policy")
        if not isinstance(policy, dict) or policy.get("kind") != "checkpoint":
            raise ValueError("Only learned-policy summaries can be aggregated")
        # Reject a mix of routes, crowd schedules, runtimes or qualification receipts before
        # comparing performance.
        for key in SHARED:
            if key not in summary or summary[key] != first[key]:
                raise ValueError(f"Summaries differ in {key}")
        if policy["scope"] != first["policy"]["scope"]:
            raise ValueError("Summaries relate differently to their training splits")
        # Rebuild the denominators from individual attempts instead of trusting a copied summary
        # table.
        metrics = summarize(summary["rounds"], summary["invalidated_rounds"])
        if metrics != summary["metrics"]:
            raise ValueError(f"Stored metrics for seed {policy['seed']} do not follow from its rounds")
        if metrics["scheduled"] != 100 or policy["seed"] in rows:
            raise ValueError("Each seed needs exactly one summary covering 100 scheduled targets")
        attempted = metrics["attempted"]
        rows[policy["seed"]] = {
            "seed": policy["seed"], "checkpoint_sha256": policy["sha256"],
            "training_record_sha256": policy["training_record_sha256"], **metrics,
            **{f"{outcome}_rate_over_attempted": metrics["outcomes"][outcome] / attempted
               for outcome in OUTCOMES if outcome != "success"},
        }
    if set(rows) != set(seeds):
        raise ValueError(f"Expected exactly the seeds {tuple(seeds)}")
    # Give each independent policy one vote, regardless of how many legs it attempted.
    ordered = [rows[seed] for seed in seeds]
    rates = ("success_coverage", "failure_rate_over_attempted",
             "collision_rate_over_attempted", "timeout_rate_over_attempted")
    return {
        "schema": SCHEMA, **{key: first[key] for key in SHARED}, "scope": first["policy"]["scope"],
        "denominators": {"success_coverage": "successful targets / 100 scheduled targets per policy",
                         "rates_over_attempted": "outcome count / attempted targets per policy",
                         "segment_means": "mean over that policy's successful target segments",
                         "across_seeds": "mean and sample SD over independently trained policies"},
        "seeds": ordered,
        "across_seeds": {
            **{name: _spread([row[name] for row in ordered]) for name in rates},
            **{name: _spread([row["successful_segment_means"][name] for row in ordered])
               for name in SEGMENT_MEANS},
        },
        # Counts describe total exposure. Statistical variation above is measured across policies.
        "pooled_counts": {name: sum(row[name] for row in ordered) for name in
                          ("scheduled", "attempted", "successful", "failed", "unattempted",
                           "contact_flags", "clearance_flags", "invalidated_round_attempts")},
    }

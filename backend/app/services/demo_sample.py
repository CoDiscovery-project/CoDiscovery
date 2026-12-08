"""Two synthetic sources and their verified aggregations for the seven-day walkthrough."""
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from ..demo_replay import QUESTION, question_key
from ..schemas.selection import SelectionResult

SOURCES = {"DAU": "app.user_active_d", "CTR": "app.ad_perf_board_d"}


def is_sample_run(ctx):
    return (ctx.deps.settings.DEMO_MODE and question_key(ctx.query) == QUESTION
            and not ctx.clarifications and not ctx.confirmed_assets
            and ctx.plan is not None and bool(ctx.plan.requirements))


@lru_cache(maxsize=1)
def _sample_groups():
    # Each source produces exactly one value per result key before the metrics are joined.
    dau_day, ctr_day = {}, {}
    activity, clicks, impressions = defaultdict(list), defaultdict(int), defaultdict(int)
    fixture = Path(__file__).resolve().parents[1] / "fixtures" / "dau_ctr_7d_sample.csv"
    with fixture.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            date = row["dt"]
            counts = {k: int(v) for k, v in row.items() if k != "dt"}
            dau_day[date] = counts["ios_dau"] + counts["android_dau"] - counts["both_dau"]
            daily_clicks = daily_impressions = 0
            for platform in ("iOS", "Android"):
                prefix = platform.lower()
                activity[platform].append(counts[prefix + "_dau"])
                daily_clicks += counts[prefix + "_clicks"]
                daily_impressions += counts[prefix + "_impressions"]
                clicks[platform] += counts[prefix + "_clicks"]
                impressions[platform] += counts[prefix + "_impressions"]
            ctr_day[date] = daily_clicks / daily_impressions if daily_impressions else None
    return {
        "day": {"DAU": dau_day, "CTR": ctr_day},
        "platform": {"DAU": {k: sum(v) / len(v) for k, v in activity.items()},
                     "CTR": {k: clicks[k] / v if v else None for k, v in impressions.items()}},
    }


def compatible_sample_sources(axis, child_sources):
    groups = _sample_groups().get(axis)
    if not groups or groups["DAU"].keys() != groups["CTR"].keys():
        return set()
    if {m for m, _ in child_sources} == SOURCES.keys() and all(SOURCES[m] in ids for m, ids in child_sources):
        return set(SOURCES.values())
    return set()


def selected_sample_views(selection: SelectionResult):
    chosen = {metric for pick in selection.primary for metric in pick.covers
              if SOURCES.get(metric) == pick.asset_id}
    if chosen != SOURCES.keys():
        return None
    views = {}
    for axis, metrics in _sample_groups().items():
        views[axis] = [{"key": key, "dau": dau, "ctr": metrics["CTR"][key]}
                       for key, dau in metrics["DAU"].items()]
    dates = list(_sample_groups()["day"]["DAU"])
    return {"start": min(dates), "end": max(dates), **views}

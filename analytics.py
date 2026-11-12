"""Deterministic dashboard analytics from user-provided research exports.

The Neo4j CSV files contain aggregates. Reconstructing the *full* underlying
network from a top-10 OD extract is not possible; show subgraph as a subset.
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

FILES = {
    "zones": "neo4j_zones.csv",
    "od": "neo4j_top_od.csv",
    "pickups": "neo4j_top_pickup.csv",
    "dropoffs": "neo4j_top_dropoff.csv",
    "netflow": "neo4j_top_netflow.csv",
    "constraints": "neo4j_constraints.csv",
    "ml": "ml_benchmark.csv",
    "features": "ml_spark_feature_importance.csv",
    "time_segments": "ml_time_segments.csv",
    "distance_segments": "ml_distance_segments.csv",
}


def read_snapshots() -> dict:
    data = {name: pd.read_csv(DATA / filename) for name, filename in FILES.items()}
    data["manifest"] = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    validate_snapshots(data)
    return data


def validate_snapshots(data: dict):
    zones = data["zones"]
    if len(zones) != 260:
        raise ValueError(f"Ekspor Neo4j berisi {len(zones)} zona; seharusnya 260.")
    expected = {"zone_id", "zone_name", "inbound", "outbound", "pagerank", "net_flow", "community_id"}
    if not expected.issubset(zones.columns):
        raise ValueError("Skema CSV Neo4j tidak lengkap.")
    if zones.zone_id.duplicated().any():
        raise ValueError("zone_id Neo4j tidak unik.")
    if int(zones["inbound"].sum()) != int(zones["outbound"].sum()):
        raise ValueError("Agregasi arus masuk dan keluar tidak seimbang secara keseluruhan.")
    if not (zones["inbound"] - zones["outbound"] == zones["net_flow"]).all():
        raise ValueError("Data net_flow tidak sama dengan inbound - outbound.")
    if data["od"]["trip_count"].lt(0).any():
        raise ValueError("Ditemukan trip_count negatif.")
    if data["ml"]["mae_minutes"].isna().any():
        raise ValueError("Metrik Machine Learning tidak valid.")


def summarize(data: dict) -> dict:
    zones, od, ml = data["zones"], data["od"], data["ml"]
    best = ml.loc[ml["mae_minutes"].idxmin()]
    baseline = ml.loc[ml["model"].str.contains("Linear Regression")].iloc[0]
    top_od = od.sort_values("trip_count", ascending=False).iloc[0]
    top_pu = zones.sort_values("outbound", ascending=False).iloc[0]
    top_do = zones.sort_values("inbound", ascending=False).iloc[0]
    worst = zones.sort_values("net_flow").iloc[0]
    top_pr = zones.sort_values("pagerank", ascending=False).iloc[0]
    return {
        "zones": int(len(zones)),
        "trips_graph": int(zones["outbound"].sum()),
        "community_count": int(zones["community_id"].nunique()),
        "best_model": str(best["model"]),
        "best_mae": float(best["mae_minutes"]),
        "baseline_mae": float(baseline["mae_minutes"]),
        "mae_reduction_pct": float(100 * (baseline["mae_minutes"] - best["mae_minutes"]) / baseline["mae_minutes"]),
        "top_od_origin": str(top_od["source_zone"]),
        "top_od_dest": str(top_od["target_zone"]),
        "top_od_trips": int(top_od["trip_count"]),
        "top_pickup_zone": str(top_pu["zone_name"]),
        "top_pickup_trips": int(top_pu["outbound"]),
        "top_dropoff_zone": str(top_do["zone_name"]),
        "top_dropoff_trips": int(top_do["inbound"]),
        "worst_flow_zone": str(worst["zone_name"]),
        "worst_flow": int(worst["net_flow"]),
        "pagerank_zone": str(top_pr["zone_name"]),
        "pagerank_value": float(top_pr["pagerank"]),
    }


def community_counts(zones: pd.DataFrame) -> pd.DataFrame:
    out = zones.groupby("community_id", as_index=False).agg(zones=("zone_id", "count"))
    out["share_percent"] = 100 * out["zones"] / len(zones)
    return out.sort_values("zones", ascending=False)


def od_with_labels(od: pd.DataFrame) -> pd.DataFrame:
    result = od.copy()
    result["corridor"] = result["source_zone"] + " → " + result["target_zone"]
    return result


def graph_nodes_for_neo4j_export(data: dict) -> pd.DataFrame:
    """All exported node metrics; NOT a reconstructed full-edge network."""
    return data["zones"].copy()

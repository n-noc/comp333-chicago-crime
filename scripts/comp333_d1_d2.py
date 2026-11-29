"""Run with python scripts/comp333_d1_d2.py data/crimes_integrated.csv."""
import sys
import numpy as np
import pandas as pd


def audit(path):
    missing = pd.Series(dtype="int64")
    rows = 0
    any_missing = 0
    far_examples = []
    weather_parts = []
    distance_parts = []
    for batch in pd.read_csv(path, chunksize=100_000, dtype={"ID": str, "IUCR": str, "Beat": str}):
        nulls = batch.replace(r"^\s*$", np.nan, regex=True).isna()
        missing = missing.add(nulls.sum(), fill_value=0)
        rows += len(batch)
        any_missing += nulls.any(axis=1).sum()
        nearest = batch["dist_nearest_station_km"]
        far_examples.append(batch.loc[nearest.gt(30), [
            "ID", "Block", "Latitude", "Longitude", "dist_nearest_station_km"
        ]])
        distance_parts.append(nearest.to_numpy())
        weather_parts.append(batch[["hour_lst", "temp_c", "precip_mm"]].drop_duplicates())

    summary = pd.DataFrame({"count": missing.astype(int), "percent": missing * 100 / rows})
    print(f"D1: {rows:,} rows, {len(missing)} columns, {any_missing:,} rows with any missing value")
    print(summary.sort_values("count", ascending=False).to_string(float_format=lambda x: f"{x:.4f}"))
    far = pd.concat(far_examples, ignore_index=True)
    print(f"\nD2: {len(far)} crime records >30 km from every station")
    print(far.to_string(index=False))
    distances = pd.Series(np.concatenate(distance_parts))
    weather = pd.concat(weather_parts, ignore_index=True).drop_duplicates()
    for name, values in [
        ("nearest station km", distances),
        ("temperature °C (distinct crime-linked hours)", weather["temp_c"]),
    ]:
        observed = values.dropna()
        q1, q3 = observed.quantile([0.25, 0.75])
        lower = q1 - 1.5 * (q3 - q1)
        upper = q3 + 1.5 * (q3 - q1)
        flagged = observed.lt(lower) | observed.gt(upper)
        print(f"{name}: n={len(observed):,}, Q1={q1:.4f}, Q3={q3:.4f}, "
              f"fences=({lower:.4f}, {upper:.4f}), flagged={flagged.sum():,}, "
              f"range=({observed.min():.4f}, {observed.max():.4f})")
    print("Negative precipitation hours:", weather["precip_mm"].lt(0).sum())
    print(weather.loc[weather["temp_c"].isin([weather["temp_c"].min(), weather["temp_c"].max()]),
                      ["hour_lst", "temp_c"]].head(8).to_string(index=False))


if __name__ == "__main__":
    audit(sys.argv[1])

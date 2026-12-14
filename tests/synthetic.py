"""Small fake table with the same 32 columns as data/crimes_integrated.csv.

For tests and smoke runs only: the values are random, so F1 scores computed on it mean
nothing. Real results come from running the scripts on the real integrated table.
"""
import numpy as np
import pandas as pd

COLUMNS = [
    "ID", "Case Number", "Date", "Block", "IUCR", "Primary Type", "Description",
    "Location Description", "Arrest", "Domestic", "Beat", "District", "Ward", "Community Area",
    "FBI Code", "Year", "Updated On", "Latitude", "Longitude", "Community Name", "TOT_POP",
    "MEDINC", "INCPERCAP", "UNEMP_RATE", "Station Name", "Station Address", "temp_c", "precip_mm",
    "dist_own_station_km", "dist_nearest_station_km", "nearest_station_district", "hour_lst",
]


def make_synthetic(n=20_000, seed=0):
    rng = np.random.default_rng(seed)
    iucr_codes = np.array([f"{i:04d}" for i in range(300)])
    iucr = rng.choice(iucr_codes, n)
    arrest_p = (np.arange(300) % 10) / 12          # arrest probability depends on IUCR
    arrest = rng.random(n) < arrest_p[iucr.astype(int)]

    start = pd.Timestamp("2020-01-01").value // 10**9
    secs = rng.integers(0, 6 * 365 * 86400, n)
    dates = pd.to_datetime(start + secs, unit="s").floor("min")
    # Placeholder-looking times, as in the real data.
    dates = dates.where(rng.random(n) > 0.04, dates.normalize())
    dates = dates.where(rng.random(n) > 0.02, dates.normalize() + pd.Timedelta(hours=12))

    district = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 61], n)
    ward = rng.integers(0, 51, n).astype(float)
    ward[rng.random(n) < 0.002] = np.nan
    area = rng.integers(1, 78, n).astype(float)
    area[district == 61] = np.nan
    lat = rng.uniform(41.65, 42.02, n)
    lon = rng.uniform(-87.9, -87.53, n)
    missing_xy = rng.random(n) < 0.015
    lat[missing_xy] = lon[missing_xy] = np.nan
    precip = np.where(rng.random(n) < 0.1, rng.exponential(2, n), 0.0)
    precip[rng.random(n) < 0.15] = np.nan
    locs = ["STREET", "RESIDENCE", "APARTMENT", "HOTEL / MOTEL", "HOTEL/MOTEL", "OTHER (SPECIFY)"]
    loc_desc = rng.choice(locs, n).astype(object)
    loc_desc[rng.random(n) < 0.005] = np.nan
    blocks = np.array([f"{i:03d}XX W STREET {i}" for i in range(2_000)] + ["0000X N UNKNOWN AVE"])

    df = pd.DataFrame({
        "ID": np.arange(10_000_000, 10_000_000 + n),
        "Case Number": [f"J{i:07d}" for i in range(n)],
        "Date": dates.strftime("%Y-%m-%d %H:%M:%S"),
        "Block": rng.choice(blocks, n),
        "IUCR": iucr,
        "Primary Type": rng.choice(["THEFT", "BATTERY", "NARCOTICS", "CRIM SEXUAL ASSAULT",
                                    "CRIMINAL SEXUAL ASSAULT"], n),
        "Description": rng.choice([f"DESC {i}" for i in range(400)], n),
        "Location Description": loc_desc,
        "Arrest": arrest,
        "Domestic": rng.random(n) < 0.2,
        "Beat": district * 100 + rng.integers(1, 30, n),
        "District": district,
        "Ward": ward,
        "Community Area": area,
        "FBI Code": rng.choice(["02", "06", "08B", "18"], n),
        "Year": dates.year,
        "Updated On": "2026-11-01 15:40:00",
        "Latitude": lat,
        "Longitude": lon,
        "Community Name": pd.Series(area).map(lambda a: f"AREA {int(a)}" if a == a else np.nan),
        "TOT_POP": area * 1000.0,
        "MEDINC": area * 900.0 + 20_000,
        "INCPERCAP": area * 500.0 + 15_000,
        "UNEMP_RATE": area / 300,
        "Station Name": [f"STATION {d}" if d != 61 else np.nan for d in district],
        "Station Address": [f"{d} MAIN ST" if d != 61 else np.nan for d in district],
        "temp_c": rng.normal(10, 11, n).round(1),
        "precip_mm": precip,
        "dist_own_station_km": rng.gamma(2, 1.2, n),
        "dist_nearest_station_km": rng.gamma(2, 1.0, n),
        "nearest_station_district": rng.choice(range(1, 13), n).astype(float),
        "hour_lst": dates.floor("h").strftime("%Y-%m-%d %H:%M"),
    })
    df.loc[missing_xy, ["dist_own_station_km", "dist_nearest_station_km",
                        "nearest_station_district"]] = np.nan
    assert list(df.columns) == COLUMNS
    return df


def write_synthetic(folder, n=20_000, seed=0):
    """Write crimes_integrated.csv and a stratified test_ids.csv into folder; return paths."""
    from sklearn.model_selection import train_test_split
    df = make_synthetic(n, seed)
    data, ids = folder / "crimes_integrated.csv", folder / "test_ids.csv"
    df.to_csv(data, index=False)
    _, test_ids = train_test_split(df["ID"], test_size=0.2, stratify=df["Arrest"], random_state=42)
    pd.DataFrame({"id": test_ids.sort_values().to_numpy()}).to_csv(ids, index=False)
    return data, ids

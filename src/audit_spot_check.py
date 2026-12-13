"""Independent spot check of the cleaning audit, run on the RAW crime export
(not the integrated table), so its counts differ slightly from audit.md.

Run:  python -B src/audit_spot_check.py path/to/Crimes_-_2001_to_Present.csv
Output is saved in results/cleaning/audit_spot_check.txt.
"""
import sys

import pandas as pd

df = pd.read_csv(sys.argv[1], low_memory=False)
print("rows", len(df), "| arrest rate", round(df["Arrest"].mean(), 4))

m = df["Location Description"].isna()
print("Location Description missing", m.sum(), "| arrest rate", round(df.loc[m, "Arrest"].mean(), 4))

m = df["Latitude"].isna()
print("Latitude missing", m.sum(), "| arrest rate", round(df.loc[m, "Arrest"].mean(), 4))

counts = df["Case Number"].value_counts()
repeated = counts[counts > 1]
print("repeated Case Numbers", len(repeated), "| rows", repeated.sum(),
      "| extra rows", repeated.sum() - len(repeated))
print("Primary Type of repeated rows",
      df[df["Case Number"].isin(repeated.index)]["Primary Type"].value_counts().to_dict())

t = pd.to_datetime(df["Date"], format="%m/%d/%Y %I:%M:%S %p")
for hour in (0, 12):
    m = (t.dt.hour == hour) & (t.dt.minute == 0) & (t.dt.second == 0)
    print(f"exactly {hour:02d}:00:00", m.sum(), "| arrest rate", round(df.loc[m, "Arrest"].mean(), 4))

print("CRIM SEXUAL ASSAULT", (df["Primary Type"] == "CRIM SEXUAL ASSAULT").sum(),
      "| CRIMINAL SEXUAL ASSAULT", (df["Primary Type"] == "CRIMINAL SEXUAL ASSAULT").sum())
print("District 61", (df["District"] == 61).sum(), "| Ward 0", (df["Ward"] == 0).sum(),
      "| Community Area 0", (df["Community Area"] == 0).sum(),
      "| Block contains UNKNOWN AVE", df["Block"].str.contains("UNKNOWN AVE", na=False).sum())
print("rows south of latitude 41.5 (outside Chicago):",
      df.loc[df["Latitude"] < 41.5, ["ID", "Latitude", "Longitude"]].to_dict("records"))

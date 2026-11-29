from pathlib import Path
import json
import pandas as pd

repo = Path(__file__).resolve().parents[2]
files = sorted((repo/'notebooks/data/weather').glob('*.csv'))
weather = pd.concat([pd.read_csv(p, low_memory=False).assign(source_file=p.name) for p in files], ignore_index=True)
hourly_reports = weather[weather['REPORT_TYPE'].str.strip().isin(['FM-15','FM-16'])].copy()
parts = hourly_reports['REM'].str.extract(r'\b(?:METAR|SPECI)\s+KORD\s+(\d{2})(\d{2})(\d{2})Z\b')
date = pd.to_datetime(hourly_reports['DATE'])
parsed = parts.notna().all(axis=1)
offset_minutes = (pd.to_numeric(parts[1])*60 + pd.to_numeric(parts[2]) - date.dt.hour*60 - date.dt.minute) % (24*60)
summary = {
 'hourly_reports': len(hourly_reports),
 'parsed_KORD_METAR_or_SPECI_remarks': int(parsed.sum()),
 'unparsed_remarks': int((~parsed).sum()),
 'UTC_minus_CSV_clock_minutes_modulo_24h': {str(int(k)):int(v) for k,v in offset_minutes[parsed].value_counts().items()},
 'rows_disagreeing_with_fixed_UTC_minus_6_clock': int((parsed & offset_minutes.ne(360)).sum()),
 'duplicate_key_surplus_rows': int(weather.duplicated(['STATION','DATE','REPORT_TYPE']).sum()),
 'full_row_duplicates_excluding_source_filename': int(weather.drop(columns='source_file').duplicated().sum()),
 'limitation': 'Clock comparison only, modulo 24 hours. This does not reconstruct full UTC dates, prove publication availability, or cover remarks that did not parse.'
}
folder=repo/'results/integration'
(folder/'weather_timing_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
repeated=weather[weather.duplicated(['STATION','DATE','REPORT_TYPE'],keep=False)]
records=[]
for key, group in repeated.groupby(['STATION','DATE','REPORT_TYPE']):
 differing=[c for c in group if group[c].astype('string').fillna('<missing>').nunique()>1]
 records.append({'key':list(key),'differing_columns':differing,'records':json.loads(group[['source_file','STATION','DATE','REPORT_TYPE','HourlyDryBulbTemperature','HourlyPrecipitation','REM',*([c for c in differing if c not in ['source_file','STATION','DATE','REPORT_TYPE','HourlyDryBulbTemperature','HourlyPrecipitation','REM']])]].to_json(orient='records'))})
(folder/'weather_duplicate_details.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(summary,indent=2))

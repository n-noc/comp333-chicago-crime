from pathlib import Path
import json
import pandas as pd
repo=Path(__file__).resolve().parents[2]
folder=repo/'results/integration'
a=pd.read_csv(repo/'notebooks/data/cmap_community_snapshots_2026.csv',usecols=['GEOID','GEOG'])
b=pd.read_csv(repo/'notebooks/data/community_areas.csv')
assert a.GEOID.notna().all() and a.GEOID.is_unique
assert b.area_numbe.notna().all() and b.area_numbe.is_unique
c=a.merge(b,left_on='GEOID',right_on='area_numbe',how='outer',validate='one_to_one',indicator=True)
def norm(s):
 return s.str.upper().str.replace(r'[^A-Z ]','',regex=True).str.replace(r'^THE ','',regex=True).str.strip()
c['normalized_name_match']=norm(c.GEOG).eq(norm(c.community))
summary={'cmap_rows':len(a),'lookup_rows':len(b),'matched_codes':int(c['_merge'].eq('both').sum()),'unmatched_codes':int(c['_merge'].ne('both').sum()),'normalized_name_disagreements':int((~c.normalized_name_match).sum())}
assert summary['matched_codes']==77 and summary['unmatched_codes']==0
assert summary['normalized_name_disagreements']==0
(folder/'community_crosswalk_check.json').write_text(json.dumps(summary,indent=2)+'\n')
(folder/'community_crosswalk_records.json').write_text(c.to_json(orient='records',indent=2)+'\n')
print(summary)

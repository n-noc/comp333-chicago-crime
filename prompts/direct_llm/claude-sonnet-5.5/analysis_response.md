**The type of offence is by far the strongest signal.** 29 of the 200 reports led to an arrest (14.5%, roughly ±5 points at this sample size). I counted everything by hand.

## What's related to arrest

| Group | Arrests / reports | Rate |
|---|---|---|
| Narcotics | 8 / 8 | 100% |
| Handgun possession | 5 / 5 | 100% |
| Police or protected employee as victim | 3 / 4 | 75% |
| Retail theft | 2 / 9 | 22% |
| Battery (all, overlaps the row above) | 7 / 41 | 17% |
| Other theft (not retail) | 1 / 38 | 3% |
| Motor vehicle theft | 0 / 11 | 0% |
| Robbery | 0 / 9 | 0% |

## Patterns

- **Police-discovered offences end in arrest.** With drugs and gun possession, finding the offence and catching the person usually happen together.
- **The detailed description matters.** Gun *possession* was 5/5, but reckless *discharge*, also a weapons violation, was 0/3.
- **Sidewalks look high (7/18), but mostly because of offence type.** Five of those seven arrests are drugs or guns.
- **Domestic makes no difference:** 6/41 domestic vs. 23/159 non-domestic, both about 15%.
- **District 1 (the Loop area) looks high at 6/13**, with a mix of offences. With this many districts, one could easily stand out by chance.
- **Neighbourhood income shows no clear difference** by eye. Arrests may be slightly closer to the police station, but that's a rough impression I wouldn't rely on.

## How I'd predict

| New report | Estimated chance of arrest |
|---|---|
| Drug or gun possession | Very high (about 85–95%) |
| Victim is police or a protected employee | Fairly high (about 50–70%) |
| Retail theft | About 25% |
| Vehicle theft or robbery | Low (under 10%) |
| Everything else | About 7–10% |

For a yes/no answer, predict **arrest only for drugs, gun possession, or police/protected-employee victims**. On these rows that gets 186/200 right (93%) and catches 16 of 29 arrests, with one false alarm. Always guessing "no arrest" gets 85.5%.

That 93% is optimistic, because I chose the rule after seeing the same rows I scored it on.

## Confidence

- **High:** drugs and gun possession have much higher arrest rates than average. Even 13/13 doesn't mean 100%, though; the plausible floor is around 75%.
- **Moderate:** vehicle theft, robbery and non-retail theft are below average.
- **Low:** the police-victim, retail theft, district and distance findings, which rest on few cases or rough comparisons.

I didn't systematically test time of day, year, coordinates or unemployment.

With the full dataset, I'd train on older years and test on newer ones, using logistic regression or gradient boosting. I'd report precision and recall, not just accuracy. I'd also avoid treating IUCR, type, description and FBI code as independent evidence, since they largely encode the same thing.

These predictions describe **where arrests get recorded, not where crime happens or who is guilty**. Using them to direct policing could reinforce existing enforcement patterns.

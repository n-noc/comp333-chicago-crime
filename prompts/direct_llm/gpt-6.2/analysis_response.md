## **1. Most important fields for predicting arrests**

Based on the 200 reports, the strongest predictors appear to be **IUCR, Primary Type and Description**, followed by Location Description.

| Field                        | Predictive importance |
| ---------------------------- | --------------------- |
| IUCR                         | Very high             |
| Description                  | Very high             |
| Primary Type                 | Very high             |
| FBI Code                     | High                  |
| Location Description         | Moderate              |
| Domestic                     | Low to moderate       |
| Date and time                | Low                   |
| Distance from police station | Low                   |
| District, Beat, Ward         | Low                   |
| Community demographics       | Low                   |

IUCR, Description, Primary Type and FBI Code contain overlapping information. I would prioritize IUCR because it identifies the specific offense.

## **2. Strongest observed patterns**

| Offense                                       | Observed arrest rate |
| --------------------------------------------- | -------------------- |
| Narcotics                                     | 8/8 (100%)           |
| Aggravated battery of a police officer (0454) | 2/2 (100%)           |
| Unlawful handgun possession (143A)            | 5/5 (100%)           |
| Weapons violations overall                    | 5/8 (62.5%)          |
| Retail theft (0860)                           | 2/9 (22.2%)          |
| Simple domestic battery (0486)                | 3/17 (17.6%)         |
| Violation of order of protection (4387)       | 1/6 (16.7%)          |
| Reckless firearm discharge (1477)             | 0/3 (0%)             |

### **High likelihood of arrest**

- Narcotics possession and distribution.
- Unlawful weapon possession.
- Battery against police officers.

These offenses may be more likely to involve direct police contact or an immediately identifiable suspect.

### **Low likelihood of arrest**

- Motor vehicle theft.
- Criminal damage.
- Ordinary theft.
- Robbery.
- Identity theft.
- Credit card fraud.
- Telephone harassment.
- Simple assault.

The seriousness of a crime does not necessarily translate into a higher probability of arrest.

## **3. How I would predict new reports**

I would use the following initial probability estimates, adjusting them according to the specific offense and its circumstances.

Estimated arrest probabilities

Narcotics

95%

Unlawful weapon possession

90%

Battery against police officers

85%

Retail theft in department stores

50%

Simple domestic battery

20%

Violation of order of protection

20%

Simple battery

10%

Burglary

8%

Robbery

5%

Ordinary theft

4%

Deceptive practice

4%

Motor vehicle theft

3%

Criminal damage

2%

These are heuristic estimates, not statistically calibrated probabilities.

I would also:

- Compare the exact IUCR code before relying on the broader crime category.
- Use location type to distinguish incidents such as retail theft from ordinary property theft.
- Avoid relying heavily on neighborhood income, unemployment or population, since these may introduce bias and misleading correlations.
- Test a classification threshold around 0.25–0.35 if the objective is to maximize F1 score, rather than automatically using 0.50.

## **4. Confidence and limitations**

My confidence is **moderate overall**.

- **High confidence:** Narcotics and unlawful weapon possession are the strongest positive predictors in this sample.
- **Moderate confidence:** Ordinary theft, motor vehicle theft and criminal damage are negative predictors.
- **Low confidence:** Geographic, demographic and time-related patterns.

With approximately 28 arrests out of 200 reports, the dataset is highly imbalanced. Predicting no arrest for every report would achieve approximately 86% accuracy but an F1 score of zero for the arrest class.

Additionally, 100% observed arrest rates in small categories do not guarantee that future reports will result in arrests.

**Overall, I would prioritize the specific offense code, use location type as a secondary predictor, and avoid overfitting to geographic or demographic characteristics.**

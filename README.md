# Country Development Segments

A Streamlit app that places a country into one of three development segments (under-developed, developing or developed) from nine health, trade and income indicators. Unsupervised learning: PCA for structure, K-Means for the segments, with DBSCAN tested as an alternative.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-red)

## Table of Contents
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Inputs and Output](#inputs-and-output)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Segment Profiles and Recommendations](#segment-profiles-and-recommendations)
- [Limitations](#limitations)
- [Tech Stack](#tech-stack)


## Features
- One form, one answer: enter the nine indicators and get the segment, the most similar countries and a side-by-side comparison with a typical country of that segment.
- Skewness treatment and scaling in a single scikit-learn pipeline, so new inputs are processed exactly like the training data.
- Cluster count and algorithm are justified with silhouette scores and a stability check.
- Trains itself on first launch if no saved model is found (a few seconds).

## Project Structure
```
country_development_segments/
├── app.py                  # Streamlit interface
├── train.py                # preprocessing, PCA, K-Means, DBSCAN, evaluation
├── src/
│   ├── __init__.py
│   └── model.py            # features, pipeline
├── data/
│   └── country_data.csv
├── models/                 # model.joblib and metrics.json are created by training
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation
```bash
git clone https://github.com/Aditya-Sonwane/Country-Development-Segments.git
cd country_development_segments
python -m venv .venv
source .venv/bin/activate        
pip install -r requirements.txt
```

## Usage
```bash
python train.py          
streamlit run app.py
```

## Inputs and Output
| Input | Meaning |
| --- | --- |
| Child mortality | Deaths under age 5 per 1,000 live births |
| Exports, Imports | Share of GDP |
| Health spending | Share of GDP |
| Net income per person | US$ per year |
| Inflation | Annual % |
| Life expectancy | Years at birth |
| Fertility rate | Children per woman |
| GDP per capita | US$ |

The output is the segment, how typical the country is of it, the three most similar countries in the data, and a comparison table.

## Dataset
- **Source:** the "Unsupervised Learning on Country Data" dataset (HELP International), a public socio-economic and health table used for aid-prioritisation exercises.
- **Size:** 167 countries, nine numeric indicators plus the country name. No missing values, no duplicate rows, all indicators are numeric.
- **Why not 5,000 rows:** there are only about 200 countries in the world, so a country-level segmentation cannot have thousands of rows. Padding it with synthetic or repeated rows would be dishonest and would distort the clusters. Every country available is used.
- **Date:** the data is a single snapshot from the early 2010s. Segments reflect that period, not today.

## Methodology
1. **Data checks:** missing values, duplicates and dtypes (all clean).
2. **Skewness:** inflation (5.1), exports (2.4), income (2.2), GDP per capita (2.2), imports (1.9) and child mortality (1.4) are strongly right-skewed. A Yeo-Johnson power transform (it handles negative inflation, which a plain log cannot) brings every indicator within ±0.2 skewness.
3. **Scaling:** each indicator is standardised after the transform, so no indicator dominates because of its units.
4. **PCA:** fitted on the transformed data. Four components are kept because they explain 92% of the variance (the first two explain 72%).
5. **K-Means:** clustering in the four-component space, with the number of clusters compared by silhouette score. Three clusters are used to match the under-developed / developing / developed framing.
6. **DBSCAN:** a grid over `eps` and `min_samples`, keeping only runs with at least two clusters and at most 15% noise points.
7. **Segment names:** clusters are ranked by their mean on the first principal component, which rises with income, GDP and life expectancy and falls with child mortality and fertility.
8. **Evaluation:** silhouette score and a stability check (re-clustering random 80% subsamples and comparing with the full result using the adjusted Rand index). There is no train/test split: with 167 countries every row is used for fitting.

## Results
### PCA
| Component | Variance explained | Cumulative |
| --- | --- | --- |
| PC1 | 55.0% | 55.0% |
| PC2 | 16.6% | 71.6% |
| PC3 | 13.3% | 84.9% |
| PC4 | 7.1% | 92.1% |

Scree plot: a sharp drop after PC1, a gentler one after PC3, then components below 4% each.

| Indicator | PC1 loading | PC2 loading |
| --- | --- | --- |
| Child mortality | -0.43 | 0.10 |
| Exports | 0.25 | 0.55 |
| Health spending | 0.15 | -0.05 |
| Imports | 0.11 | 0.75 |
| Net income | 0.41 | -0.13 |
| Inflation | -0.22 | -0.21 |
| Life expectancy | 0.41 | -0.19 |
| Fertility rate | -0.39 | 0.08 |
| GDP per capita | 0.42 | -0.14 |

PC1 is an overall development axis: income, GDP and life expectancy against child mortality and fertility. PC2 is trade openness: exports and imports.

### K-Means: choosing the number of clusters
| K | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- |
| Silhouette | 0.366 | 0.284 | 0.265 | 0.253 | 0.247 | 0.279 |

K=2 scores highest, but it only splits countries into developed and not developed. K=3 is used to give the three segments the brief asks for, at a lower silhouette (0.284), which means the groups touch rather than being sharply separated. Development is a continuum, so that is expected. Stability across subsamples (adjusted Rand index) is 0.90: most countries keep their segment, but those near a boundary can switch.

### K-Means against DBSCAN
| | K-Means (K=3) | DBSCAN (best allowed run) |
| --- | --- | --- |
| Settings | 3 clusters | eps 2.0, min_samples 3 |
| Silhouette | 0.284 | 0.407 |
| Clusters | 51 / 65 / 51 | 161 and 3, plus 3 noise points |
| Segments usable | Yes | No |

DBSCAN's silhouette is higher only because it puts almost every country into one giant cluster. Development varies smoothly with no empty gaps between groups, so a density-based method has nothing to separate. K-Means is the chosen model. DBSCAN cannot also score a new country, so the app does not use it.

## Segment Profiles and Recommendations
Mean of the original indicators in each segment:

| Indicator | Under-developed (51) | Developing (65) | Developed (51) |
| --- | --- | --- | --- |
| Child mortality | 87.0 | 25.0 | 6.4 |
| Exports (% GDP) | 26.6 | 42.4 | 54.0 |
| Health spending (% GDP) | 6.3 | 5.6 | 8.9 |
| Imports (% GDP) | 43.9 | 42.9 | 55.0 |
| Net income (US$) | 2,310 | 17,439 | 31,604 |
| Inflation (%) | 11.1 | 10.1 | 1.5 |
| Life expectancy (years) | 60.5 | 72.0 | 78.7 |
| Fertility rate | 4.8 | 2.5 | 1.7 |
| GDP per capita (US$) | 1,067 | 8,652 | 30,357 |

Typical countries, those closest to each segment's centre: Tajikistan, Gambia, Tanzania, Zambia, Mali and Burkina Faso (under-developed); Jamaica, Suriname, Armenia, Azerbaijan and Paraguay (developing); Poland, South Korea, Croatia, Sweden and Finland (developed).

**Recommendations**
- **Under-developed:** highest priority for aid. Child mortality is 14 times that of the developed group and fertility is nearly three times higher. Target child and maternal health, nutrition, clean water and schooling first.
- **Developing:** the largest group. Health spending is the lowest of the three and inflation is high. Strengthen health systems, create jobs and stabilise prices to move up.
- **Developed:** low need for aid. Resources are better spent on sustaining growth and trade partnerships.

## Limitations
- 167 countries is a small sample. Segments near a boundary are unstable (stability 0.90) and the silhouette of 0.28 shows overlapping groups.
- Segments come from the nine indicators together, not from GDP alone. Several wealthy oil exporters (Qatar, Kuwait, UAE, Brunei, Bahrain) land in the developing group because their trade shares, inflation and health profile differ from the typical developed country.
- Three segments is a framing choice from the brief, not a structure forced by the data: the best silhouette is at K=2.
- The data is an early-2010s snapshot and national averages hide inequality inside a country.
- Inputs outside the range of the 167 countries trigger a warning in the app.

## Tech Stack
Python, scikit-learn, pandas, NumPy, SciPy, Streamlit, joblib.


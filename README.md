# FairPrice Property

A machine learning project that estimates the price of a resale property in Dubai from its community, type, size, floor, year built, view, furnishing, condition and parking. The model is served through a small Streamlit website that shows an estimated price and a likely range.

> **Important:** this is a learning project built on a public Kaggle dataset. It is **not** a property valuation tool and should not be used for real buying or selling decisions. See [Limitations](#limitations).

## Results

The model is a Linear Regression trained on the log of the price. It was tested on 10,000 properties (20%) that it never saw during training.

| Measure | Linear Regression | Naive baseline (always predicts the average) |
|---|---|---|
| R² (on log price) | 0.979 | 0.000 |
| Mean absolute error | $117,547 | $736,342 |
| Median percent error | 10.2% | 69.1% |
| Properties within 20% of the real price | 80.4% | 11.5% |

- A Random Forest was also tested. It scored R² 0.978 and a median error of 10.5%, so the simpler and easier to explain Linear Regression was chosen.
- The website fills in some details (zone, coordinates, metro and distance to Burj Khalifa) from a profile of the chosen community instead of asking the user. A simulation of this on the test data gave a median error of 10.5% and 79.9% within 20%, almost the same as with full information.
- Error is not equal everywhere: the median error is about 13% for the cheapest fifth of properties and about 9% for the most expensive. About 1.2% of test properties were off by more than 50%.

## Data

- **Source:** a public Kaggle dataset, "Dubai Real Estate Sales and Rentals 2020-2026" (author: sergionefedov).
- **Size used:** 50,000 secondary-sales listings, 29 columns, listed between January 2020 and April 2026.
- **Source not verified:** the original Kaggle page could not be opened when I last checked, and the data is very clean and uniform. It may be synthetic (computer generated). I treat the results as a demonstration of the method, not as a statement about the real Dubai market.

The raw data files are not included in this repository. Download them from Kaggle and place them in `data/raw/`.

## What I did

1. **Understand the data:** shape, missing values (only floor numbers, all for villas), price distribution (right-skewed, so the log price was used).
2. **Clean the data:** duplicates, wrong values, 3,429 listings with a build year after the listing year were flagged, not deleted.
3. **Features and outliers:** property age, months since 2020, floor ratio, walk-to-metro flag; 256 luxury outliers checked and kept. Price-based columns were removed to avoid data leakage.
4. **Charts:** price by community, bedrooms, size and time.
5. **Models:** Linear Regression vs Random Forest vs a naive baseline, compared on the same test data.
6. **Save the model and check errors:** model and column lists saved with joblib; error checked by price band.
7. **Website:** Streamlit app that loads the saved model and shows the estimate and a range of about plus or minus 20%.

## Project structure

```
fairprice-property/
├── app/app.py          Streamlit website
├── data/raw/           original Kaggle files (not in the repository)
├── data/clean/         cleaned and feature data
├── models/             saved model, column lists, community profile, options
├── notebooks/          one notebook per week (week1 to week7)
├── docs/  sql/  dashboard/
├── requirements.txt
└── README.md
```

## How to run the website

```
pip install -r requirements.txt
python -m streamlit run app/app.py
```

Then open `http://localhost:8501` in the browser. The saved model files in `models/` are needed.

## Limitations

- The data source could not be verified and may be synthetic.
- The model is trained on listings up to April 2026 and does not know about later market changes.
- The website uses the typical (median) location values of a community, not the exact building or street.
- Estimates are least accurate for cheaper properties and for very large luxury villas.
- A range of plus or minus 20% covers about 80% of test properties, not all of them.

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib, joblib, Streamlit, Jupyter Notebook.

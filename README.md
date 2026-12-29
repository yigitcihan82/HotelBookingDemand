# Hotel Booking – predicting cancellations at booking time

FEE308 Data Mining final project · Team **Hotel Booking**: Batıkan Avşar (23040102031), Yiğit Cihan (23040102042)

**Question.** Using only information available when a booking is made, can we predict whether it will be cancelled, and which model does this best against a majority-class baseline?

## Work split

| Part | Notebook | Member |
|---|---|---|
| Shared: data dictionary, split, EDA | `YigitCihan_…_FEE308_1.ipynb` | Yiğit Cihan |
| Shared: preparation pipeline, evaluation protocol | `BatikanAvsar_…_FEE308_1.ipynb` | Batıkan Avşar |
| Individual path: mutual information; logistic regression, k-NN, random forest, HistGradientBoosting | `BatikanAvsar_…_FEE308_2.ipynb` | Batıkan Avşar |
| Individual path: LightGBM gain importance; decision tree, naive Bayes, extra trees, LightGBM | `YigitCihan_…_FEE308_2.ipynb` | Yiğit Cihan |
| Joint: team table, robustness checks, subgroups | `YigitCihan_…_FEE308_3.ipynb` | both |

`BatikanAvsar_23040102031_HotelBooking_FEE308_common.py` holds everything both members must share: cleaning, features, split, folds, metrics and the threshold rule.

## Data

*Hotel booking demand*, N. Antonio, A. de Almeida and L. Nunes, Data in Brief 22 (2019) 41–49, doi: 10.1016/j.dib.2018.11.126, licence CC BY 4.0; single-file version by J. Mostipak on Kaggle. The file is expected at `data/hotel_bookings.csv` (119,390 rows, 32 columns). If it is missing, download it from
<https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand> and unzip it into `data/`, or run

```
kaggle datasets download -d jessemostipak/hotel-booking-demand -p data --unzip
```

## Reproduce

Python 3.13.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the notebooks top to bottom in this order (Restart → Run All, or `jupyter nbconvert --to notebook --execute --inplace <file>`):

1. `YigitCihan_23040102042_HotelBooking_FEE308_1.ipynb` – creates the split
2. `BatikanAvsar_23040102031_HotelBooking_FEE308_1.ipynb`
3. `BatikanAvsar_23040102031_HotelBooking_FEE308_2.ipynb`
4. `YigitCihan_23040102042_HotelBooking_FEE308_2.ipynb`
5. `YigitCihan_23040102042_HotelBooking_FEE308_3.ipynb` – needs the results of 3 and 4

All seeds are 42. The split and folds are stored in `results/split_indices.csv`. By default all CPU cores are used; set the environment variable `HOTEL_N_JOBS` to limit this. Tables are written to `results/`, figures to `figures/`.

## Main results

| Setting | Random forest | LightGBM | Decision tree | k-NN | Logistic regression | Dummy |
|---|---|---|---|---|---|---|
| CV PR-AUC, all rows, full feature set | **0.938** | 0.933 | 0.899 | 0.914 | 0.872 | 0.370 |
| CV PR-AUC without exact duplicates | 0.786 | **0.795** | 0.739 | 0.707 | 0.701 | 0.277 |

The random forest wins under the agreed protocol (test PR-AUC 0.940), but part of that score comes from exact duplicate rows; see notebook 3, section 3.

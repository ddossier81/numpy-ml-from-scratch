# Data

| File | Rows | Description | Source |
| --- | --- | --- | --- |
| `iris.csv` | 150 | Sepal and petal measurements of three iris species | Fisher (1936), via the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris) |
| `polynomial_200.csv` | 200 | Synthetic: one input, one noisy polynomial output | Generated |
| `noisy_polynomial.csv` | 300 | Synthetic: a polynomial of unstated degree with Gaussian noise | Generated |
| `boston_housing_reduced.csv` | 506 | Three columns of the Boston housing data: `INDUS`, `RM`, `PRICE` | Harrison and Rubinfeld (1978) |
| `banknote_authentication.csv` | 1,372 | Two wavelet features of banknote images and a forged/genuine label (no header row) | [UCI: Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) |
| `heart_disease_cleveland.csv` | 303 | 13 clinical measurements and a binary heart disease label | [UCI: Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland subset |
| `bank_marketing.csv` | 41,188 | Telemarketing calls of a Portuguese bank, 20 features, semicolon-separated | [UCI: Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (`bank-additional-full.csv`) |

Notebook 01 also downloads MNIST into `data/mnist/` on first run (about 11 MB). That folder is
ignored by git.

## Notes

- **Bank marketing.** The authors ask that this paper is cited when the data is used: S. Moro,
  P. Cortez and P. Rita, "A Data-Driven Approach to Predict the Success of Bank Telemarketing",
  *Decision Support Systems* 62, 2014. The `duration` column is only known after a call has ended;
  notebook 05 discusses what that means for the results.
- **Boston housing.** The full data set contains a variable derived from the racial composition of
  neighbourhoods and has been withdrawn from several libraries for that reason. Only the three
  columns listed above are included here.
- The UCI data sets are distributed under the Creative Commons Attribution 4.0 licence.

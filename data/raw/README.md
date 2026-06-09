# Data — Raw

Place your raw dataset files here.

## Option 1: Use sklearn (default, no file needed)
The pipeline loads directly from `sklearn.datasets.load_breast_cancer()`.

## Option 2: Use UCI CSV
Download from: https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic)
Save as: `data/raw/breast_cancer.csv`

Then run: `python main.py --data-source csv`

## File Format
Columns: id, diagnosis (M/B), 30 feature columns, Unnamed:32

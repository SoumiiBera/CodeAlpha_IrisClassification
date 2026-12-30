# CodeAlpha_IrisClassification
Classifies Iris flowers (setosa, versicolor, virginica) from sepal and petal measurements.

## Run
    pip install -r requirements.txt
    python iris_classification.py

## Method
Data from Iris.csv (Kaggle: saurabh00007/iriscsv), 80/20 stratified split, feature scaling, Logistic Regression.

Checked for missing values and summary statistics, and plotted a pairplot, species counts and a confusion matrix.

## Results
- Test accuracy: 93.3% (28 of 30 correct)
- 5-fold cross-validation accuracy: 96%

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Load data (150 flowers, 4 measurements, 3 species)
df = pd.read_csv("Iris.csv")
X = df.drop(columns=["Id", "Species"]).values  # Id is only a row number
y = df["Species"].str.replace("Iris-", "")

# Check the data and visualise it
print(df.isnull().sum())
print(df.describe())
sns.pairplot(df.drop(columns="Id"), hue="Species")
plt.show()
sns.countplot(x="Species", data=df)
plt.title("Count of Iris Flower Species")
plt.show()

# 2. Keep 20% of the data aside for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Scale the features and train the model
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
model.fit(X_train, y_train)

# 4. Evaluate
pred = model.predict(X_test)
print("Test accuracy:", round(accuracy_score(y_test, pred), 3))
print("5-fold CV accuracy:", round(cross_val_score(model, X, y, cv=5).mean(), 3))
print(classification_report(y_test, pred))

# 5. Confusion matrix
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
plt.title("Iris Classification - Confusion Matrix")
plt.savefig("confusion_matrix.png", bbox_inches="tight")
plt.show()

# 6. Predict a new flower: sepal length, sepal width, petal length, petal width (cm)
sample = [[5.1, 3.5, 1.4, 0.2]]
print("New flower is:", model.predict(sample)[0])

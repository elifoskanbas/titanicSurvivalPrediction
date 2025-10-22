# Titanic Survival Prediction 🚢

This project demonstrates a machine learning pipeline for predicting passenger survival on the Titanic using the `RandomForestClassifier` from scikit-learn. The dataset is loaded from the Hugging Face datasets library and preprocessed before training.

---

## Dataset

The dataset is loaded using the `datasets` library:

```python
from datasets import load_dataset

dataset = load_dataset("phihung/titanic")
print(dataset)
```

Output
```python
DatasetDict({
    train: Dataset({
        features: ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp', 'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked'],
        num_rows: 891
    })
})
```
Data Preprocessing
We preprocess the dataset as follows:
Fill missing values:
Pclass → median
Age → mode
SibSp → median
Embarked → mode
Parch → mode
Encode categorical features (Sex, Embarked, Parch) using one-hot encoding.
Drop irrelevant features: Name, Ticket, Cabin.


```python
import pandas as pd

df = pd.DataFrame(dataset["train"])

df["Pclass"] = df["Pclass"].fillna(df["Pclass"].median())
df["Age"] = df["Age"].fillna(df["Age"].mode()[0])
df["SibSp"] = df["SibSp"].fillna(df["SibSp"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Parch"] = df["Parch"].fillna(df["Parch"].mode()[0])

df_encoded = pd.get_dummies(df, columns=["Sex", "Embarked", "Parch"])
df_encoded = df_encoded.drop(["Name", "Ticket", "Cabin"], axis=1)
```


Train-Test Split
```python
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(df_encoded, test_size=0.2, random_state=42)

X_train = train_df.iloc[:, 2:]
X_test = test_df.iloc[:, 2:]
y_train = train_df.iloc[:, 1]
y_test = test_df.iloc[:, 1]
```
Model Training
We use RandomForestClassifier to train the model. Other classifiers are commented out for easy experimentation.

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

classifier = RandomForestClassifier(n_estimators=200, random_state=42)
# classifier = LogisticRegression(random_state=42)
# classifier = KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2)
# classifier = SVC(kernel="linear", random_state=42)
# classifier = GaussianNB()

classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("Accuracy: ", acc)
```
Output:
Accuracy: 0.8156

Conclusion
The Random Forest model achieved an accuracy of approximately 81.56% in predicting survival on the Titanic dataset. Further improvements could include hyperparameter tuning, feature engineering, or trying ensemble methods.

If you want, I can also make a **shorter version suitable for GitHub with badges, sections, and a neat table of classifiers** to make it look more professional. Do you want me to do that?

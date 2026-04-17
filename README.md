# =========================
# 1. Upload ZIP File
# =========================
from google.colab import files
uploaded = files.upload()

# =========================
# 2. Extract ZIP
# =========================
import zipfile

zip_name = list(uploaded.keys())[0]

with zipfile.ZipFile(zip_name, 'r') as zip_ref:
    zip_ref.extractall("data")

# =========================
# 3. Load Dataset
# =========================
import pandas as pd

df = pd.read_csv("data/Teen_Mental_Health_Dataset.csv")

print("First 5 rows:")
display(df.head())

# =========================
# 4. Basic Info
# =========================
print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
display(df.describe())

# =========================
# 5. Handle Missing Values
# =========================
df = df.dropna()

# =========================
# 6. Convert Categorical to Numeric
# =========================
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])

# =========================
# 7. Split Data
# =========================
from sklearn.model_selection import train_test_split

# Assume last column is target
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 8. Train Model
# =========================
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train, y_train)

# =========================
# 9. Predictions
# =========================
y_pred = model.predict(X_test)

# =========================
# 10. Evaluation
# =========================
from sklearn.metrics import accuracy_score, classification_report

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# =========================
# 11. Visualization
# =========================
import matplotlib.pyplot as plt

df.hist()
plt.show()

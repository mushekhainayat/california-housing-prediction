
# =========================
# 1. IMPORT LIBRARIES
# =========================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# =========================
# 2. LOAD DATASET
# =========================
# change filename if needed
df = pd.read_csv("california_housing_dataset.csv")

# =========================
# 3. BASIC EXPLORATION
# =========================
print("HEAD:\n", df.head())
print("\nTAIL:\n", df.tail())
print("\nSAMPLE:\n", df.sample(5))
print("\nSHAPE:", df.shape)
print("\nCOLUMNS:", df.columns)
print("\nDESCRIBE:\n", df.describe())

# =========================
# 4. MISSING VALUES
# =========================
print("\nMissing values:\n", df.isnull().sum())

# Fill missing values with median
df = df.fillna(df.median(numeric_only=True))

# =========================
# 5. DUPLICATES
# =========================
print("\nDuplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

# =========================
# 6. OUTLIER TREATMENT (IQR METHOD)
# =========================
def remove_outliers(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        data = data[(data[col] >= lower_bound) & (data[col] <= upper_bound)]
    return data

num_cols = ['longitude','latitude','housing_median_age','total_rooms',
            'total_bedrooms','population','households','median_income',
            'median_house_value']

df = remove_outliers(df, num_cols)

# =========================
# 7. CORRELATION ANALYSIS
# =========================
corr = df.corr(numeric_only=True)

plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# correlation with target
target_corr = corr["median_house_value"].sort_values(ascending=False)
print("\nCorrelation with target:\n", target_corr)

# individual scatter plots
features = ['median_income','total_rooms','housing_median_age',
            'population','households','total_bedrooms']

for col in features:
    plt.figure()
    sns.scatterplot(x=df[col], y=df["median_house_value"])
    plt.title(f"{col} vs Median House Value")
    plt.show()

# =========================
# 8. TRAIN-TEST SPLIT
# =========================
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 9. LINEAR REGRESSION MODEL
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# =========================
# 10. MODEL EVALUATION
# =========================
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMODEL PERFORMANCE:")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)

# =========================
# 11. ACTUAL VS PREDICTED GRAPH
# =========================
plt.figure(figsize=(8,6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted House Values")
plt.show()

# =========================
# 12. RESIDUAL PLOT
# =========================
residuals = y_test - y_pred

plt.figure(figsize=(8,6))
sns.histplot(residuals, kde=True)
plt.title("Residual Distribution")
plt.show()
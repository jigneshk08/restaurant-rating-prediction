import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("Dataset .csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())


# Target variable
y = df["Aggregate rating"]

# Input features
X = df.drop(columns=["Aggregate rating"])


# Rating text and color are directly related
# to the aggregate rating.
X = X.drop(columns=["Rating color", "Rating text"])

# Restaurant ID is only an identifier
X = X.drop(columns=["Restaurant ID"])


categorical_features = X.select_dtypes(
    include=["object"]
).columns

numerical_features = X.select_dtypes(
    exclude=["object"]
).columns

print("\nCategorical Features:")
print(list(categorical_features))

print("\nNumerical Features:")
print(list(numerical_features))


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            SimpleImputer(strategy="median"),
            numerical_features
        ),

        (
            "categorical",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    )
                )
            ]),
            categorical_features
        )
    ]
)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)

model = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),

    (
        "regressor",
        DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=5,
            random_state=42
        )
    )
])


print("\nTraining model...")

model.fit(X_train, y_train)

print("Model training completed!")

y_pred = model.predict(X_test)

print("\nPredictions completed!")


mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)


print("\n================================")
print("MODEL PERFORMANCE")
print("================================")

print("Mean Squared Error:", mse)

print("Root Mean Squared Error:", rmse)

print("R² Score:", r2)


feature_names = (
    model
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    model
    .named_steps["regressor"]
    .feature_importances_
)

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)


print("\n================================")
print("TOP 10 IMPORTANT FEATURES")
print("================================")

print(feature_importance.head(10).to_string(index=False))


sample = X_test.iloc[[0]]

prediction = model.predict(sample)

print("\n================================")
print("SAMPLE PREDICTION")
print("================================")

print("Predicted Rating:", prediction[0])

print("Actual Rating:", y_test.iloc[0])

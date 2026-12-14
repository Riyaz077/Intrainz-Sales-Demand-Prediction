"""Train and compare Linear Regression and Random Forest."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL, FIGURE_DIR, NUMERIC, OUTPUT_DIR, SEED, TARGET


def build_pipeline(estimator) -> Pipeline:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    prep = ColumnTransformer([
        ("num", numeric, NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", estimator)])


def train_models(df: pd.DataFrame):
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=SEED),
    }
    folds = KFold(5, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, estimator in models.items():
        pipe = build_pipeline(estimator)
        cv = cross_val_score(pipe, X_train, y_train, cv=folds, scoring="r2")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append({"model": name, "cv_r2": cv.mean(), "test_r2": r2_score(y_test, pred),
                     "mae": mean_absolute_error(y_test, pred),
                     "rmse": root_mean_squared_error(y_test, pred)})
        fitted[name] = pipe
    results = pd.DataFrame(rows).round(3)
    results.to_csv(OUTPUT_DIR / "model_results.csv", index=False)

    # Choose the model by cross-validation, not by the test score
    best = results.loc[results["cv_r2"].idxmax(), "model"]
    imp = permutation_importance(fitted[best], X_test, y_test, n_repeats=10, random_state=SEED)
    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values()
    importance.plot.barh()
    plt.title(f"Feature importance ({best})")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_importance.png", dpi=120)
    plt.close()
    return results, best, importance.sort_values(ascending=False)

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score


# --------- Config ---------
N_LAGS = 7            # how many previous closes to use as features
TEST_FRACTION = 0.2   # last 20% as test
TARGET_SHIFT = -1     # predict next day's Close (shift -1)

def load_data(file_path):
    """Load data from a CSV file into a pandas DataFrame."""
    return pd.read_csv(file_path)


def train_test_split_time(X: pd.DataFrame, y: pd.Series, test_fraction: float):
    n = len(X)
    n_test = max(1, int(round(n * test_fraction)))
    split = n - n_test
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def make_lags(series: pd.Series, n_lags: int) -> pd.DataFrame:
    """Create lag features: lag_1 ... lag_n for the given series."""
    data = {}
    for i in range(1, n_lags + 1):
        data[f"lag_{i}"] = series.shift(i)
    return pd.DataFrame(data)

if __name__ == "__main__":
    data = load_data("./data/Netflix_5Y.csv")
    #print(data.head())

    close_raw = data["Close/Last"].astype(str).str.replace(r"[$,]", "", regex=True)
    close = pd.to_numeric(close_raw, errors="coerce")


    X = make_lags(close, N_LAGS)
    y = close.shift(-1)  # tomorrow's close

    data = pd.concat([X, y.rename("target")], axis=1).dropna().reset_index(drop=True)
    print(data.head())
    X, y = data.drop(columns=["target"]), data["target"]

    X_train, X_test, y_train, y_test = train_test_split_time(X, y, TEST_FRACTION)

    model = LinearRegression()
    model.fit(X_train, y_train)

    # 5) Evaluate
    pred_train = model.predict(X_train)
    pred_test = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred_test)
    rmse = root_mean_squared_error(y_test, pred_test)
    r2 = r2_score(y_test, pred_test)

    print(f"Test MAE : {mae:,.4f}")
    print(f"Test RMSE: {rmse:,.4f}")
    print(f"Test R^2 : {r2:,.4f}")
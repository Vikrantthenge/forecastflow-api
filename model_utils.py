import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

def preprocess_data(df):
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['rolling_mean'] = df.iloc[:, 1].rolling(window=3).mean().fillna(method='bfill')
    df['lag_1'] = df.iloc[:, 1].shift(1).fillna(method='bfill')
    return df

def train_model(df, model_type, forecast_horizon, test_size):
    target_col = df.columns[1]
    features = ['dayofweek', 'month', 'rolling_mean', 'lag_1']
    df = df.dropna()

    if model_type.lower() == 'prophet':
        prophet_df = df[['date', target_col]].rename(columns={'date': 'ds', target_col: 'y'})
        model = Prophet()
        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=forecast_horizon)
        forecast = model.predict(future)
        preds = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
        metrics = {"MAE": None, "RMSE": None, "R2": None}
    else:
        X = df[features]
        y = df[target_col]
        split = int(len(df) * (1 - test_size))
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        if model_type.lower() == 'linear':
            model = LinearRegression()
        elif model_type.lower() == 'randomforest':
            model = RandomForestRegressor()
        else:
            raise ValueError("Unsupported model type")

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        preds = pd.DataFrame({
            'date': df['date'].iloc[split:].values,
            'actual': y_test.values,
            'predicted': y_pred
        })

        metrics = {
            "MAE": round(mean_absolute_error(y_test, y_pred), 2),
            "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
            "R2": round(r2_score(y_test, y_pred), 2)
        }

    return preds, metrics
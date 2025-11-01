# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %%

import pandas as pd

# %%
stock_df = pd.read_csv('stock_yfinance_data.csv', parse_dates=['Date'])

# %%
unique_stocks = stock_df['Stock Name'].unique()
print(f"✅ Total unique stocks: {len(unique_stocks)}")
print(unique_stocks)

# %%
tweets = pd.read_csv('stock_tweets.csv', parse_dates=['Date'])


# %%
stock_df.head()

# %%
tweets.head()

# %%
from transformers import pipeline

finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

tweets = tweets.sort_values('Date').reset_index(drop=True)
texts = tweets['Tweet'].tolist()
results = finbert(texts, batch_size=8)

tweets['Sentiment'] = [r['label'].lower() for r in results]
tweets['Confidence'] = [r['score'] for r in results]


# %%
sentiment_map = {'positive': 1, 'neutral': 0, 'negative': -1}
tweets['SentimentScore'] = tweets['Sentiment'].map(sentiment_map)
tweets['Date'] = tweets['Date'].dt.date


# %%
daily_sentiment = tweets.groupby(['Date', 'Stock Name'])['SentimentScore'].mean().reset_index()
daily_sentiment['Date'] = pd.to_datetime(daily_sentiment['Date'])


# %%
stock_df = stock_df.rename(columns={
    'Open': 'Open_Price',
    'High': 'High_Price',
    'Low': 'Low_Price',
    'Close': 'Close_Price',
    'Adj Close': 'AdjClose_Price',
    'Volume': 'Volume'
})


# %%
stock_df.head()

# %%
merged_df_list = []

for ticker in stock_df['Stock Name'].unique():
    price_ticker_df = stock_df[stock_df['Stock Name'] == ticker].copy()
    sentiment_ticker_df = daily_sentiment[daily_sentiment['Stock Name'] == ticker].copy()

    merged = pd.merge(price_ticker_df, sentiment_ticker_df[['Date', 'SentimentScore']], how='left', on='Date')
    merged['SentimentScore'] = merged['SentimentScore'].fillna(0)
    merged['Ticker'] = ticker

    merged_df_list.append(merged)

# Combine all tickers
merged_df = pd.concat(merged_df_list, ignore_index=True)


# %%
merged_df.head()

# %%
# Save merged DataFrame to CSV
merged_df.to_csv('merged_sentiment_stock_data.csv', index=False)

print("✅ Merged dataset saved as 'merged_sentiment_stock_data.csv'")


# %%
# Make a copy to work on
fe_df = merged_df.copy()

# Sort by ticker and date
fe_df = fe_df.sort_values(by=['Stock Name', 'Date'])

# Group by ticker and calculate features
fe_df['Return'] = fe_df.groupby('Stock Name')['Close_Price'].pct_change()
fe_df['SMA_5'] = fe_df.groupby('Stock Name')['Close_Price'].transform(lambda x: x.rolling(5).mean())
fe_df['SMA_10'] = fe_df.groupby('Stock Name')['Close_Price'].transform(lambda x: x.rolling(10).mean())
fe_df['Volatility_5'] = fe_df.groupby('Stock Name')['Return'].transform(lambda x: x.rolling(5).std())

# Drop rows with NaNs from rolling features
fe_df = fe_df.dropna().reset_index(drop=True)

# Save to file (optional safety)
fe_df.to_csv('feature_engineered_data.csv', index=False)
print("✅ Feature engineering complete and saved as 'feature_engineered_data.csv'")


# %%
fe_df.head()

# %%
features = ['SMA_5', 'SMA_10', 'Volatility_5', 'SentimentScore']
target = 'Close_Price'


# %%
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

results = []

for ticker in fe_df['Ticker'].unique():
    stock_data = fe_df[fe_df['Ticker'] == ticker].copy()
    
    X = stock_data[features]
    y = stock_data[target]

    # Time-aware train/test split (last 20% as test)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Predict + Evaluate
    y_pred = model.predict(X_test)
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)

    results.append({'Ticker': ticker, 'RMSE': rmse, 'MAE': mae})

# Final performance table
results_df = pd.DataFrame(results).sort_values('RMSE')
print("✅ Model performance per stock (sorted by RMSE)")
results_df


# %%
import numpy as np

directional_results = []

for ticker in fe_df['Ticker'].unique():
    stock_data = fe_df[fe_df['Ticker'] == ticker].copy()
    
    X = stock_data[features]
    y = stock_data[target]

    # Time-aware split
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Fit model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Compute directional accuracy
    y_test = y_test.reset_index(drop=True)
    y_pred = pd.Series(y_pred)

    prev_actual = y_test.shift(1)
    actual_direction = np.sign(y_test - prev_actual)
    predicted_direction = np.sign(y_pred - prev_actual)

    # Ignore the first row (NaN from shift)
    mask = ~actual_direction.isna()
    correct = (actual_direction[mask] == predicted_direction[mask]).sum()
    total = mask.sum()

    accuracy = correct / total if total > 0 else np.nan
    directional_results.append({'Ticker': ticker, 'Directional Accuracy': accuracy})

# Convert to DataFrame
directional_df = pd.DataFrame(directional_results).sort_values('Directional Accuracy', ascending=False)

print("✅ Directional Accuracy by Stock")
directional_df


# %%
features_with_sentiment = ['SMA_5', 'SMA_10', 'Volatility_5', 'SentimentScore']
features_without_sentiment = ['SMA_5', 'SMA_10', 'Volatility_5']


# %%
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
import pandas as pd

comparison_results = []

for ticker in fe_df['Ticker'].unique():
    stock_data = fe_df[fe_df['Ticker'] == ticker].copy()

    y = stock_data['Close_Price']

    def evaluate(X_features):
        X = stock_data[X_features]
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # RMSE, MAE
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        mae = mean_absolute_error(y_test, y_pred)

        # Directional accuracy
        y_test = y_test.reset_index(drop=True)
        y_pred = pd.Series(y_pred)
        prev_actual = y_test.shift(1)
        actual_direction = np.sign(y_test - prev_actual)
        predicted_direction = np.sign(y_pred - prev_actual)
        mask = ~actual_direction.isna()
        correct = (actual_direction[mask] == predicted_direction[mask]).sum()
        total = mask.sum()
        accuracy = correct / total if total > 0 else np.nan

        return rmse, mae, accuracy

    rmse_with, mae_with, acc_with = evaluate(features_with_sentiment)
    rmse_without, mae_without, acc_without = evaluate(features_without_sentiment)

    comparison_results.append({
        'Ticker': ticker,
        'RMSE_With': rmse_with,
        'RMSE_Without': rmse_without,
        'RMSE_Diff': rmse_without - rmse_with,

        'DA_With': acc_with,
        'DA_Without': acc_without,
        'DA_Diff': acc_with - acc_without
    })

comparison_df = pd.DataFrame(comparison_results).sort_values('DA_Diff', ascending=False)
comparison_df


# %%
import matplotlib.pyplot as plt

# Sort by RMSE_With for cleaner view
sorted_rmse = comparison_df.sort_values('RMSE_With')

plt.figure(figsize=(14, 6))
plt.bar(sorted_rmse['Ticker'], sorted_rmse['RMSE_With'], label='With Sentiment', alpha=0.7)
plt.bar(sorted_rmse['Ticker'], sorted_rmse['RMSE_Without'], label='Without Sentiment', alpha=0.7)
plt.title('RMSE Comparison: With vs Without Sentiment')
plt.ylabel('RMSE')
plt.xlabel('Ticker')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
sorted_da = comparison_df.sort_values('DA_With')

plt.figure(figsize=(14, 6))
plt.bar(sorted_da['Ticker'], sorted_da['DA_With'], label='With Sentiment', alpha=0.7)
plt.bar(sorted_da['Ticker'], sorted_da['DA_Without'], label='Without Sentiment', alpha=0.7)
plt.title('Directional Accuracy: With vs Without Sentiment')
plt.ylabel('Accuracy')
plt.xlabel('Ticker')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
top_da_gain = comparison_df.sort_values('DA_Diff', ascending=False).head(5)
top_da_gain[['Ticker', 'DA_With', 'DA_Without', 'DA_Diff']]


# %%
summary_gain = comparison_df.sort_values('DA_Diff', ascending=False).head(5)[
    ['Ticker', 'RMSE_With', 'RMSE_Without', 'RMSE_Diff', 'DA_With', 'DA_Without', 'DA_Diff']
]
summary_gain = summary_gain.rename(columns={
    'RMSE_With': 'RMSE (Sent)', 'RMSE_Without': 'RMSE (No Sent)',
    'DA_With': 'DirAcc (Sent)', 'DA_Without': 'DirAcc (No Sent)', 'DA_Diff': 'DirAcc Gain'
})
summary_gain


# %%
formatted_comparison = comparison_df.copy()
formatted_comparison['RMSE Gain'] = formatted_comparison['RMSE_Diff'].round(3)
formatted_comparison['DirAcc Gain'] = (formatted_comparison['DA_With'] - comparison_df['DA_Without']).round(3)

full_summary = formatted_comparison[['Ticker', 'RMSE_With', 'RMSE_Without', 'RMSE Gain', 'DA_With', 'DA_Without', 'DirAcc Gain']].sort_values('DirAcc Gain', ascending=False)
full_summary.head(10)  # show top 10


# %%
summary_gain.to_csv('summary_sentiment_gain_top5.csv', index=False)
full_summary.to_csv('summary_sentiment_comparison_all.csv', index=False)


# %%
feature_importance_results = []

for ticker in fe_df['Ticker'].unique():
    stock_data = fe_df[fe_df['Ticker'] == ticker].copy()

    X = stock_data[features_with_sentiment]
    y = stock_data['Close_Price']

    # Time-aware split
    split_idx = int(len(X) * 0.8)
    X_train = X.iloc[:split_idx]
    y_train = y.iloc[:split_idx]

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Extract importance
    importances = model.feature_importances_
    for feature, importance in zip(features_with_sentiment, importances):
        feature_importance_results.append({
            'Ticker': ticker,
            'Feature': feature,
            'Importance': importance
        })

# Format results
importance_df = pd.DataFrame(feature_importance_results)
importance_pivot = importance_df.pivot(index='Ticker', columns='Feature', values='Importance').fillna(0)
importance_pivot = importance_pivot.sort_values('SentimentScore', ascending=False)

importance_pivot.head(10)  # Show top 10 by sentiment weight


# %%
# !pip install xgboost

# %%
from xgboost import XGBRegressor

model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
model.fit(X_train, y_train)


# %%
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

xgb_results = []

for ticker in fe_df['Ticker'].unique():
    stock_data = fe_df[fe_df['Ticker'] == ticker].copy()

    X = stock_data[features_with_sentiment]
    y = stock_data['Close_Price']

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # RMSE and MAE
    rmse = mean_squared_error(y_test, y_pred) ** 0.5
    mae = mean_absolute_error(y_test, y_pred)

    # Directional Accuracy
    y_test = y_test.reset_index(drop=True)
    y_pred = pd.Series(y_pred)
    prev_actual = y_test.shift(1)
    actual_direction = np.sign(y_test - prev_actual)
    predicted_direction = np.sign(y_pred - prev_actual)
    mask = ~actual_direction.isna()
    accuracy = (actual_direction[mask] == predicted_direction[mask]).mean()

    xgb_results.append({
        'Ticker': ticker,
        'XGB_RMSE': rmse,
        'XGB_MAE': mae,
        'XGB_DirAcc': accuracy
    })

xgb_df = pd.DataFrame(xgb_results).sort_values('XGB_RMSE')
xgb_df.head(10)


# %%
# Merge results on Ticker
model_compare = comparison_df.merge(xgb_df, on='Ticker', how='inner')

# Calculate deltas (XGBoost - RF)
model_compare['RMSE_Diff'] = model_compare['XGB_RMSE'] - model_compare['RMSE_With']
model_compare['DA_Diff'] = model_compare['XGB_DirAcc'] - model_compare['DA_With']

# Sort by RMSE improvement (negative = XGB better)
model_compare_sorted = model_compare.sort_values('RMSE_Diff')
model_compare_sorted[['Ticker', 'RMSE_With', 'XGB_RMSE', 'RMSE_Diff', 'DA_With', 'XGB_DirAcc', 'DA_Diff']].head(10)


# %%
import matplotlib.pyplot as plt

# Sort for cleaner plot
plot_df = model_compare.sort_values('RMSE_With')

plt.figure(figsize=(14, 6))
plt.bar(plot_df['Ticker'], plot_df['RMSE_With'], label='Random Forest', alpha=0.7)
plt.bar(plot_df['Ticker'], plot_df['XGB_RMSE'], label='XGBoost', alpha=0.7)
plt.title('RMSE Comparison: Random Forest vs XGBoost')
plt.ylabel('RMSE')
plt.xlabel('Ticker')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
plot_df = model_compare.sort_values('DA_With')

plt.figure(figsize=(14, 6))
plt.bar(plot_df['Ticker'], plot_df['DA_With'], label='Random Forest', alpha=0.7)
plt.bar(plot_df['Ticker'], plot_df['XGB_DirAcc'], label='XGBoost', alpha=0.7)
plt.title('Directional Accuracy: Random Forest vs XGBoost')
plt.ylabel('Accuracy')
plt.xlabel('Ticker')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
import numpy as np
from sklearn.preprocessing import MinMaxScaler

def create_lstm_dataset(df, feature_cols, target_col, window_size=10):
    X, y = [], []
    scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols])

    for i in range(window_size, len(df)):
        X.append(df_scaled[feature_cols].iloc[i-window_size:i].values)
        y.append(df_scaled[target_col].iloc[i])

    return np.array(X), np.array(y), scaler



# %%
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(64, input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model



# %%
from tensorflow.keras.callbacks import EarlyStopping
lstm_results = []

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)
    
    feature_cols = ['SMA_5', 'SMA_10', 'Volatility_5', 'SentimentScore']
    target_col = 'Close_Price'
    
    try:
        X, y, scaler = create_lstm_dataset(df_ticker, feature_cols, target_col)
        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
        model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0, 
                  callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])
        
        y_pred = model.predict(X_test).flatten()
        
        # Inverse scale predictions
        y_test_unscaled = scaler.inverse_transform(np.hstack([np.zeros((len(y_test), len(feature_cols)-1)), y_test.reshape(-1, 1)]))[:, -1]
        y_pred_unscaled = scaler.inverse_transform(np.hstack([np.zeros((len(y_pred), len(feature_cols)-1)), y_pred.reshape(-1, 1)]))[:, -1]
        
        rmse = np.sqrt(np.mean((y_test_unscaled - y_pred_unscaled)**2))
        da = np.mean(np.sign(y_test_unscaled[1:] - y_test_unscaled[:-1]) ==
                     np.sign(y_pred_unscaled[1:] - y_test_unscaled[:-1]))

        lstm_results.append({'Ticker': ticker, 'LSTM_RMSE': rmse, 'LSTM_DirAcc': da})
    
    except Exception as e:
        print(f"⚠️ Skipping {ticker}: {str(e)}")
        continue

lstm_df = pd.DataFrame(lstm_results).sort_values('LSTM_RMSE')
lstm_df.head(10)


# %%
# !pip install tensorflow

# %%
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping

def create_lstm_dataset_fixed(df, feature_cols, target_col, window_size=10):
    X, y = [], []

    # Scale features
    feature_scaler = MinMaxScaler()
    df_scaled = df.copy()
    df_scaled[feature_cols] = feature_scaler.fit_transform(df[feature_cols])

    # Scale target separately
    target_scaler = MinMaxScaler()
    df_scaled[target_col] = target_scaler.fit_transform(df[[target_col]])

    for i in range(window_size, len(df_scaled)):
        X.append(df_scaled[feature_cols].iloc[i-window_size:i].values)
        y.append(df_scaled[target_col].iloc[i])

    return np.array(X), np.array(y), target_scaler

def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(64, input_shape=input_shape))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

# Run for all tickers
lstm_results_fixed = []
feature_cols = ['SMA_5', 'SMA_10', 'Volatility_5', 'SentimentScore']
target_col = 'Close_Price'

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)

    try:
        X, y, target_scaler = create_lstm_dataset_fixed(df_ticker, feature_cols, target_col)
        if len(X) < 20:
            print(f"⚠️ Skipping {ticker}: not enough data after windowing")
            continue

        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
        model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0,
                  callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])

        y_pred = model.predict(X_test).flatten()

        # Inverse transform target
        y_test_unscaled = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred_unscaled = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

        # RMSE
        rmse = np.sqrt(np.mean((y_test_unscaled - y_pred_unscaled) ** 2))

        # Directional Accuracy
        da = np.mean(np.sign(y_test_unscaled[1:] - y_test_unscaled[:-1]) ==
                     np.sign(y_pred_unscaled[1:] - y_test_unscaled[:-1]))

        lstm_results_fixed.append({'Ticker': ticker, 'LSTM_RMSE_Fixed': rmse, 'LSTM_DirAcc_Fixed': da})

    except Exception as e:
        print(f"⚠️ Skipping {ticker} due to error: {str(e)}")

# Final results
lstm_fixed_df = pd.DataFrame(lstm_results_fixed).sort_values('LSTM_RMSE_Fixed')
lstm_fixed_df.head(10)


# %%
# Merge predictions on common index
ensemble_df = rf_preds_df.copy()
ensemble_df['XGB_Pred'] = xgb_preds_df['XGB_Pred']
ensemble_df['LSTM_Pred'] = lstm_preds_df['LSTM_Pred']

# Ensemble prediction: simple average
ensemble_df['Ensemble_Pred'] = ensemble_df[['RF_Pred', 'XGB_Pred', 'LSTM_Pred']].mean(axis=1)


# %% [markdown]
# ensemble

# %%
from sklearn.ensemble import RandomForestRegressor

rf_preds = []

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)
    X = df_ticker[features_with_sentiment]
    y = df_ticker['Close_Price']

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    for i in range(len(y_test)):
        rf_preds.append({
            'Ticker': ticker,
            'Index': i,
            'Actual': y_test.iloc[i],
            'RF_Pred': y_pred[i]
        })

rf_preds_df = pd.DataFrame(rf_preds)


# %%
from xgboost import XGBRegressor

xgb_preds = []

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)
    X = df_ticker[features_with_sentiment]
    y = df_ticker['Close_Price']

    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    for i in range(len(y_test)):
        xgb_preds.append({
            'Ticker': ticker,
            'Index': i,
            'XGB_Pred': y_pred[i]
        })

xgb_preds_df = pd.DataFrame(xgb_preds)


# %%
lstm_preds = []

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)
    try:
        X, y, target_scaler = create_lstm_dataset_fixed(df_ticker, feature_cols=features_with_sentiment, target_col='Close_Price')
        if len(X) < 20:
            continue

        split_idx = int(0.8 * len(X))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
        model.fit(X_train, y_train, epochs=30, batch_size=16, verbose=0,
                  callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])

        y_pred = model.predict(X_test).flatten()

        y_test_unscaled = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred_unscaled = target_scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

        for i in range(len(y_test_unscaled)):
            lstm_preds.append({
                'Ticker': ticker,
                'Index': i,
                'LSTM_Pred': y_pred_unscaled[i]
            })

    except Exception as e:
        print(f"⚠️ Skipping {ticker} due to error: {str(e)}")

lstm_preds_df = pd.DataFrame(lstm_preds)


# %%
# Merge predictions on common index
ensemble_df = rf_preds_df.copy()
ensemble_df['XGB_Pred'] = xgb_preds_df['XGB_Pred']
ensemble_df['LSTM_Pred'] = lstm_preds_df['LSTM_Pred']

# Ensemble prediction: simple average
ensemble_df['Ensemble_Pred'] = ensemble_df[['RF_Pred', 'XGB_Pred', 'LSTM_Pred']].mean(axis=1)


# %%
from sklearn.metrics import mean_squared_error

# Inverse scaled y_test if needed
y_true = ensemble_df['Actual']
y_pred = ensemble_df['Ensemble_Pred']

rmse = mean_squared_error(y_true, y_pred) ** 0.5
da = np.mean(np.sign(y_true[1:] - y_true[:-1]) == np.sign(y_pred[1:] - y_true[:-1]))

print(f"✅ Ensemble RMSE: {rmse:.4f}, Directional Accuracy: {da:.4f}")


# %%
# Merge on Ticker + Index (safe join)
ensemble_df = rf_preds_df.merge(xgb_preds_df, on=['Ticker', 'Index'])
ensemble_df = ensemble_df.merge(lstm_preds_df, on=['Ticker', 'Index'])

# Average predictions
ensemble_df['Ensemble_Pred'] = ensemble_df[['RF_Pred', 'XGB_Pred', 'LSTM_Pred']].mean(axis=1)


# %%
from sklearn.metrics import mean_squared_error

results = []

for ticker in ensemble_df['Ticker'].unique():
    df = ensemble_df[ensemble_df['Ticker'] == ticker].sort_values('Index').reset_index(drop=True)

    y_true = df['Actual'].values
    y_pred = df['Ensemble_Pred'].values

    rmse = mean_squared_error(y_true, y_pred) ** 0.5

    # Directional accuracy
    true_dir = np.sign(y_true[1:] - y_true[:-1])
    pred_dir = np.sign(y_pred[1:] - y_true[:-1])
    da = np.mean(true_dir == pred_dir)

    results.append({'Ticker': ticker, 'Ensemble_RMSE': rmse, 'Ensemble_DirAcc': da})

ensemble_eval_df = pd.DataFrame(results).sort_values('Ensemble_RMSE')
ensemble_eval_df.head(10)


# %%
print(ensemble_df.head())

# %%
compare_df = model_compare.merge(ensemble_eval_df, on='Ticker')

import matplotlib.pyplot as plt

# Sort by Ensemble RMSE
sorted_df = compare_df.sort_values('Ensemble_RMSE')

plt.figure(figsize=(14, 6))
plt.bar(sorted_df['Ticker'], sorted_df['RMSE_With'], label='Random Forest', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['XGB_RMSE'], label='XGBoost', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['LSTM_RMSE_Fixed'], label='LSTM (Fixed)', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['Ensemble_RMSE'], label='Ensemble', alpha=0.9, edgecolor='black')
plt.title('RMSE Comparison: RF vs XGB vs LSTM vs Ensemble')
plt.ylabel('RMSE')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
plt.figure(figsize=(14, 6))
plt.bar(sorted_df['Ticker'], sorted_df['DA_With'], label='Random Forest', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['XGB_DirAcc'], label='XGBoost', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['LSTM_DirAcc_Fixed'], label='LSTM (Fixed)', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['Ensemble_DirAcc'], label='Ensemble', alpha=0.9, edgecolor='black')
plt.title('Directional Accuracy: RF vs XGB vs LSTM vs Ensemble')
plt.ylabel('Directional Accuracy')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
ticker = 'AAPL'
df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)

# Parameters
window_size = 10  # input sequence length
rolling_train_size = 60  # how many days to train on
min_required = rolling_train_size + window_size + 1

if len(df_ticker) < min_required:
    raise ValueError("Not enough data for rolling window simulation.")

X_all, y_all, target_scaler = create_lstm_dataset_fixed(
    df_ticker, feature_cols=features_with_sentiment, target_col='Close_Price', window_size=window_size
)

y_true_roll, y_pred_roll = [], []

# Walk forward through dataset
for i in range(rolling_train_size, len(X_all)):
    X_train = X_all[i - rolling_train_size:i]
    y_train = y_all[i - rolling_train_size:i]
    X_test = X_all[i].reshape(1, window_size, len(features_with_sentiment))

    model = build_lstm_model(input_shape=(window_size, len(features_with_sentiment)))
    model.fit(X_train, y_train, epochs=15, batch_size=8, verbose=0)

    y_pred = model.predict(X_test).flatten()
    y_true_roll.append(y_all[i])
    y_pred_roll.append(y_pred[0])

# Inverse scale
y_true_roll_unscaled = target_scaler.inverse_transform(np.array(y_true_roll).reshape(-1, 1)).flatten()
y_pred_roll_unscaled = target_scaler.inverse_transform(np.array(y_pred_roll).reshape(-1, 1)).flatten()

# Evaluate
rmse = np.sqrt(np.mean((y_true_roll_unscaled - y_pred_roll_unscaled) ** 2))
da = np.mean(np.sign(y_true_roll_unscaled[1:] - y_true_roll_unscaled[:-1]) ==
             np.sign(y_pred_roll_unscaled[1:] - y_true_roll_unscaled[:-1]))

print(f"✅ Rolling LSTM (AAPL) — RMSE: {rmse:.4f}, Directional Accuracy: {da:.4f}")


# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))
plt.plot(y_true_roll_unscaled, label='Actual')
plt.plot(y_pred_roll_unscaled, label='Rolling LSTM Predicted')
plt.title('Rolling LSTM Prediction (AAPL)')
plt.legend()
plt.tight_layout()
plt.show()


# %%
rolling_train_size = 60  # past days to train on
window_size = 10         # LSTM sequence window


# %%
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from tensorflow.keras.callbacks import EarlyStopping

rolling_results = []

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)
    
    try:
        # Create LSTM data
        X_lstm, y_lstm, target_scaler = create_lstm_dataset_fixed(
            df_ticker, feature_cols=features_with_sentiment, target_col='Close_Price', window_size=window_size
        )
        
        # Prepare tabular features for RF and XGB
        df_ticker = df_ticker.iloc[window_size:].reset_index(drop=True)  # align with LSTM inputs
        X_tabular = df_ticker[features_with_sentiment].values
        y_true = df_ticker['Close_Price'].values
        
        rf_preds, xgb_preds, lstm_preds, y_actual = [], [], [], []

        for i in range(rolling_train_size, len(X_tabular)):
            # Tabular split
            X_train = X_tabular[i - rolling_train_size:i]
            y_train = y_true[i - rolling_train_size:i]
            X_test = X_tabular[i].reshape(1, -1)

            # RF
            rf = RandomForestRegressor(n_estimators=100, random_state=42)
            rf.fit(X_train, y_train)
            rf_pred = rf.predict(X_test)[0]

            # XGB
            xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
            xgb.fit(X_train, y_train)
            xgb_pred = xgb.predict(X_test)[0]

            # LSTM
            X_lstm_train = X_lstm[i - rolling_train_size:i]
            y_lstm_train = y_lstm[i - rolling_train_size:i]
            X_lstm_test = X_lstm[i].reshape(1, window_size, len(features_with_sentiment))

            lstm_model = build_lstm_model(input_shape=(window_size, len(features_with_sentiment)))
            lstm_model.fit(X_lstm_train, y_lstm_train, epochs=15, batch_size=8, verbose=0,
                           callbacks=[EarlyStopping(patience=3, restore_best_weights=True)])
            lstm_pred_scaled = lstm_model.predict(X_lstm_test).flatten()[0]
            lstm_pred = target_scaler.inverse_transform([[0, 0, 0, lstm_pred_scaled]])[0, -1]

            # Record
            rf_preds.append(rf_pred)
            xgb_preds.append(xgb_pred)
            lstm_preds.append(lstm_pred)
            y_actual.append(y_true[i])

        # Ensemble
        ensemble_preds = (np.array(rf_preds) + np.array(xgb_preds) + np.array(lstm_preds)) / 3

        # Metrics
        rmse_rf = mean_squared_error(y_actual, rf_preds) ** 0.5
        rmse_xgb = mean_squared_error(y_actual, xgb_preds) ** 0.5
        rmse_lstm = mean_squared_error(y_actual, lstm_preds) ** 0.5
        rmse_ens = mean_squared_error(y_actual, ensemble_preds) ** 0.5

        def dir_acc(y_true, y_pred):
            return np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred)))

        da_rf = dir_acc(y_actual, rf_preds)
        da_xgb = dir_acc(y_actual, xgb_preds)
        da_lstm = dir_acc(y_actual, lstm_preds)
        da_ens = dir_acc(y_actual, ensemble_preds)

        rolling_results.append({
            'Ticker': ticker,
            'RMSE_RF': rmse_rf, 'DA_RF': da_rf,
            'RMSE_XGB': rmse_xgb, 'DA_XGB': da_xgb,
            'RMSE_LSTM': rmse_lstm, 'DA_LSTM': da_lstm,
            'RMSE_Ensemble': rmse_ens, 'DA_Ensemble': da_ens
        })

    except Exception as e:
        print(f"⚠️ Skipping {ticker}: {e}")

rolling_eval_df = pd.DataFrame(rolling_results).sort_values('RMSE_Ensemble')
rolling_eval_df.head(10)


# %%
ensemble_df.to_csv('ensemble_predictions.csv', index=False)


# %%
ensemble_eval_df.to_csv('ensemble_evaluation_summary.csv', index=False)


# %%
model_compare.to_csv('model_comparison_summary.csv', index=False)


# %%
lstm_fixed_df.to_csv('lstm_fixed_results.csv', index=False)


# %%
rf_preds_df.to_csv('rf_predictions.csv', index=False)
xgb_preds_df.to_csv('xgb_predictions.csv', index=False)
lstm_preds_df.to_csv('lstm_predictions.csv', index=False)


# %%
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# Load your feature-engineered DataFrame
fe_df = pd.read_csv('feature_engineered_data.csv', parse_dates=['Date'])

# Parameters
rolling_train_size = 60
features = ['SMA_5', 'SMA_10', 'Volatility_5', 'SentimentScore']
target = 'Close_Price'

# Results container
rolling_rf_xgb_results = []

for ticker in fe_df['Ticker'].unique():
    df_ticker = fe_df[fe_df['Ticker'] == ticker].copy().reset_index(drop=True)

    if len(df_ticker) < rolling_train_size + 5:
        continue

    rf_preds, xgb_preds, y_actual = [], [], []

    for i in range(rolling_train_size, len(df_ticker)):
        train_df = df_ticker.iloc[i - rolling_train_size:i]
        test_df = df_ticker.iloc[i:i + 1]

        X_train = train_df[features].values
        y_train = train_df[target].values
        X_test = test_df[features].values
        y_test = test_df[target].values

        # Random Forest
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        rf_pred = rf.predict(X_test)[0]

        # XGBoost
        xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
        xgb.fit(X_train, y_train)
        xgb_pred = xgb.predict(X_test)[0]

        rf_preds.append(rf_pred)
        xgb_preds.append(xgb_pred)
        y_actual.append(y_test[0])

    def directional_accuracy(y_true, y_pred):
        return np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred)))

    rmse_rf = mean_squared_error(y_actual, rf_preds) ** 0.5
    rmse_xgb = mean_squared_error(y_actual, xgb_preds) ** 0.5
    da_rf = directional_accuracy(y_actual, rf_preds)
    da_xgb = directional_accuracy(y_actual, xgb_preds)

    rolling_rf_xgb_results.append({
        'Ticker': ticker,
        'Rolling_RMSE_RF': rmse_rf,
        'Rolling_DA_RF': da_rf,
        'Rolling_RMSE_XGB': rmse_xgb,
        'Rolling_DA_XGB': da_xgb
    })

# Create and save final results
rolling_rf_xgb_df = pd.DataFrame(rolling_rf_xgb_results).sort_values('Rolling_RMSE_RF')
rolling_rf_xgb_df.to_csv('rolling_evaluation_rf_xgb.csv', index=False)


# %%
import matplotlib.pyplot as plt

# Sort by RF RMSE for cleaner plot
sorted_df = rolling_rf_xgb_df.sort_values('Rolling_RMSE_RF')

# RMSE Comparison
plt.figure(figsize=(14, 5))
plt.bar(sorted_df['Ticker'], sorted_df['Rolling_RMSE_RF'], label='RF', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['Rolling_RMSE_XGB'], label='XGB', alpha=0.6)
plt.title('Rolling RMSE: Random Forest vs XGBoost')
plt.ylabel('RMSE')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# Directional Accuracy Comparison
plt.figure(figsize=(14, 5))
plt.bar(sorted_df['Ticker'], sorted_df['Rolling_DA_RF'], label='RF', alpha=0.6)
plt.bar(sorted_df['Ticker'], sorted_df['Rolling_DA_XGB'], label='XGB', alpha=0.6)
plt.title('Rolling Directional Accuracy: RF vs XGB')
plt.ylabel('Directional Accuracy')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
summary_table = rolling_rf_xgb_df.sort_values('Rolling_RMSE_RF')[[
    'Ticker', 'Rolling_RMSE_RF', 'Rolling_DA_RF', 'Rolling_RMSE_XGB', 'Rolling_DA_XGB'
]]

summary_table.columns = ['Ticker', 'RF_RMSE', 'RF_DA', 'XGB_RMSE', 'XGB_DA']
summary_table.head(10)


# %%
import matplotlib.pyplot as plt

# Sort for better visualization
rolling_sorted = rolling_rf_xgb_df.sort_values('Rolling_RMSE_RF')

# RMSE
plt.figure(figsize=(14, 6))
plt.bar(rolling_sorted['Ticker'], rolling_sorted['Rolling_RMSE_RF'], label='RF', alpha=0.6)
plt.bar(rolling_sorted['Ticker'], rolling_sorted['Rolling_RMSE_XGB'], label='XGB', alpha=0.6)
plt.title('Rolling RMSE: Random Forest vs XGBoost')
plt.ylabel('RMSE')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()

# Directional Accuracy
plt.figure(figsize=(14, 6))
plt.bar(rolling_sorted['Ticker'], rolling_sorted['Rolling_DA_RF'], label='RF', alpha=0.6)
plt.bar(rolling_sorted['Ticker'], rolling_sorted['Rolling_DA_XGB'], label='XGB', alpha=0.6)
plt.title('Rolling Directional Accuracy: Random Forest vs XGBoost')
plt.ylabel('Directional Accuracy')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
# Merge static and rolling RMSE for RF
static_vs_rolling = model_compare[['Ticker', 'RMSE_With']].merge(
    rolling_rf_xgb_df[['Ticker', 'Rolling_RMSE_RF']], on='Ticker', how='inner'
)

plt.figure(figsize=(14, 6))
plt.bar(static_vs_rolling['Ticker'], static_vs_rolling['RMSE_With'], label='Static RF RMSE', alpha=0.6)
plt.bar(static_vs_rolling['Ticker'], static_vs_rolling['Rolling_RMSE_RF'], label='Rolling RF RMSE', alpha=0.6)
plt.title('Static vs Rolling RMSE: Random Forest')
plt.ylabel('RMSE')
plt.xticks(rotation=45)
plt.legend()
plt.tight_layout()
plt.show()


# %%
# Merge LSTM results
model_compare = model_compare.merge(lstm_fixed_df[['Ticker', 'LSTM_RMSE_Fixed']], on='Ticker', how='left')

# Merge Ensemble results
model_compare = model_compare.merge(ensemble_eval_df[['Ticker', 'Ensemble_RMSE']], on='Ticker', how='left')


# %%
rmse_cols = ['RMSE_With', 'XGB_RMSE', 'LSTM_RMSE_Fixed', 'Ensemble_RMSE']

# Convert all to numeric safely
for col in rmse_cols:
    model_compare[col] = pd.to_numeric(model_compare[col], errors='coerce')


# %%
leaderboard = model_compare[['Ticker'] + rmse_cols].copy()
leaderboard = leaderboard.set_index('Ticker')

# Compute best model and RMSE
leaderboard['Best_Model'] = leaderboard.idxmin(axis=1)
leaderboard['Best_RMSE'] = leaderboard.min(axis=1)
leaderboard = leaderboard.reset_index()


# %%
# Reload core files
model_compare = pd.read_csv('model_comparison_summary.csv')
lstm_fixed_df = pd.read_csv('lstm_fixed_results.csv')
ensemble_eval_df = pd.read_csv('ensemble_evaluation_summary.csv')

# Merge in LSTM and Ensemble results
model_compare = model_compare.merge(lstm_fixed_df[['Ticker', 'LSTM_RMSE_Fixed']], on='Ticker', how='left')
model_compare = model_compare.merge(ensemble_eval_df[['Ticker', 'Ensemble_RMSE']], on='Ticker', how='left')


# %%
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

rmse_cols = ['RMSE_With', 'XGB_RMSE', 'LSTM_RMSE_Fixed', 'Ensemble_RMSE']
for col in rmse_cols:
    model_compare[col] = pd.to_numeric(model_compare[col], errors='coerce')

leaderboard = model_compare[['Ticker'] + rmse_cols].copy()
leaderboard = leaderboard.set_index('Ticker')
leaderboard['Best_Model'] = leaderboard[rmse_cols].idxmin(axis=1)
leaderboard['Best_RMSE'] = leaderboard[rmse_cols].min(axis=1)
leaderboard = leaderboard.reset_index()

# Plot
leaderboard_sorted = leaderboard.sort_values('Best_RMSE')
plt.figure(figsize=(14, 6))
sns.barplot(data=leaderboard_sorted, x='Ticker', y='Best_RMSE', hue='Best_Model')
plt.title('📊 Best Model per Ticker (Lowest RMSE)')
plt.ylabel('RMSE')
plt.xlabel('Ticker')
plt.xticks(rotation=45)
plt.legend(title='Model')
plt.tight_layout()
plt.show()


# %%
# Reload your saved evaluation CSVs
model_compare = pd.read_csv('model_comparison_summary.csv')
lstm_fixed_df = pd.read_csv('lstm_fixed_results.csv')
ensemble_eval_df = pd.read_csv('ensemble_evaluation_summary.csv')

# Merge additional metrics
model_compare = model_compare.merge(lstm_fixed_df[['Ticker', 'LSTM_RMSE_Fixed', 'LSTM_DirAcc_Fixed']], on='Ticker', how='left')
model_compare = model_compare.merge(ensemble_eval_df[['Ticker', 'Ensemble_RMSE', 'Ensemble_DirAcc']], on='Ticker', how='left')


# %%
# Directional Accuracy Leaderboard
da_cols = ['DA_With', 'XGB_DirAcc', 'LSTM_DirAcc_Fixed', 'Ensemble_DirAcc']

for col in da_cols:
    model_compare[col] = pd.to_numeric(model_compare[col], errors='coerce')

da_leaderboard = model_compare[['Ticker'] + da_cols].copy().set_index('Ticker')
da_leaderboard['Best_Model'] = da_leaderboard[da_cols].idxmax(axis=1)
da_leaderboard['Best_DA'] = da_leaderboard[da_cols].max(axis=1)
da_leaderboard = da_leaderboard.reset_index()

# Plot
import seaborn as sns
import matplotlib.pyplot as plt

da_sorted = da_leaderboard.sort_values('Best_DA')

plt.figure(figsize=(14, 6))
sns.barplot(data=da_sorted, x='Ticker', y='Best_DA', hue='Best_Model')
plt.title('📈 Best Model per Ticker (Directional Accuracy)')
plt.ylabel('Directional Accuracy')
plt.xlabel('Ticker')
plt.xticks(rotation=45)
plt.legend(title='Model')
plt.tight_layout()
plt.show()


# %%
import seaborn as sns
import matplotlib.pyplot as plt

# Extract relevant columns
heatmap_df = model_compare[['Ticker', 'RMSE_With', 'XGB_RMSE', 'LSTM_RMSE_Fixed', 'Ensemble_RMSE',
                            'DA_With', 'XGB_DirAcc', 'LSTM_DirAcc_Fixed', 'Ensemble_DirAcc']].copy()

# Convert all to numeric in case any are strings
for col in heatmap_df.columns[1:]:
    heatmap_df[col] = pd.to_numeric(heatmap_df[col], errors='coerce')

# Invert RMSE (since lower is better — for visual clarity, we want high = better)
rmse_cols = ['RMSE_With', 'XGB_RMSE', 'LSTM_RMSE_Fixed', 'Ensemble_RMSE']
heatmap_df[rmse_cols] = heatmap_df[rmse_cols].apply(lambda x: -x)

# Set Ticker as index
heatmap_df = heatmap_df.set_index('Ticker')

# Plot heatmap
plt.figure(figsize=(16, 8))
sns.heatmap(
    heatmap_df,
    cmap="RdYlGn",
    annot=True,
    fmt=".2f",
    linewidths=0.5,
    cbar_kws={'label': '← Worse     Score     Better →'}
)
plt.title("🔥 Model Performance Heatmap (Negated RMSE + Directional Accuracy)")
plt.tight_layout()
plt.show()


# %%
fe_df = pd.read_csv('feature_engineered_data.csv', parse_dates=['Date'])


# %%
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# Step 1: Define return target
return_df = fe_df.copy()
return_df = return_df.sort_values(by=['Ticker', 'Date'])
return_df['Return_Target'] = return_df.groupby('Ticker')['Close_Price'].pct_change().shift(-1)
return_df = return_df.dropna(subset=['Return_Target'])

# Step 2: Prepare for modeling
features = ['SMA_5', 'SMA_10', 'Volatility_5', 'SentimentScore']
target = 'Return_Target'

# Step 3: Train/test split by ticker and evaluate
results = []

for ticker in return_df['Ticker'].unique():
    df_ticker = return_df[return_df['Ticker'] == ticker].copy()
    df_ticker = df_ticker.dropna(subset=features + [target])
    
    if len(df_ticker) < 100:
        continue

    split_index = int(len(df_ticker) * 0.8)
    train_df = df_ticker.iloc[:split_index]
    test_df = df_ticker.iloc[split_index:]

    X_train = train_df[features].values
    y_train = train_df[target].values
    X_test = test_df[features].values
    y_test = test_df[target].values

    # RF model
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    # XGB model
    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)

    # Directional accuracy function
    def directional_accuracy(true, pred):
        return np.mean(np.sign(true) == np.sign(pred))

    results.append({
        'Ticker': ticker,
        'RF_RMSE_Return': mean_squared_error(y_test, rf_preds) ** 0.5,
        'XGB_RMSE_Return': mean_squared_error(y_test, xgb_preds) ** 0.5,
        'RF_DA_Return': directional_accuracy(y_test, rf_preds),
        'XGB_DA_Return': directional_accuracy(y_test, xgb_preds),
    })

# Create results DataFrame
return_target_results = pd.DataFrame(results).sort_values('XGB_RMSE_Return')

# Save to CSV if needed
return_target_results.to_csv('return_prediction_results.csv', index=False)

# Optional: display top 10
return_target_results.head(10)


# %%
import matplotlib.pyplot as plt

tickers = return_df['Ticker'].unique()
n_tickers = len(tickers)
n_cols = 5
n_rows = int(np.ceil(n_tickers / n_cols))

plt.figure(figsize=(18, n_rows * 3))

plot_num = 1

for ticker in tickers:
    df_ticker = return_df[return_df['Ticker'] == ticker].copy()
    df_ticker = df_ticker.dropna(subset=features + ['Return_Target'])

    if len(df_ticker) < 100:
        continue

    split_index = int(len(df_ticker) * 0.8)
    train_df = df_ticker.iloc[:split_index]
    test_df = df_ticker.iloc[split_index:].copy()

    X_train = train_df[features].values
    y_train = train_df['Return_Target'].values
    X_test = test_df[features].values
    y_test = test_df['Return_Target'].values

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)

    xgb = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    xgb.fit(X_train, y_train)
    xgb_preds = xgb.predict(X_test)

    test_df['Actual'] = y_test
    test_df['RF'] = rf_preds
    test_df['XGB'] = xgb_preds

    plt.subplot(n_rows, n_cols, plot_num)
    plt.plot(test_df['Date'], test_df['Actual'], label='Actual', color='black')
    plt.plot(test_df['Date'], test_df['RF'], label='RF', alpha=0.6)
    plt.plot(test_df['Date'], test_df['XGB'], label='XGB', alpha=0.6)
    plt.axhline(0, linestyle='--', color='gray')
    plt.title(ticker)
    plt.xticks(rotation=30)
    plt.tight_layout()
    plot_num += 1

# Add one legend for the whole figure
handles, labels = plt.gca().get_legend_handles_labels()
plt.figlegend(handles, labels, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.02))
plt.suptitle('Actual vs Predicted Daily Returns (All Tickers)', y=1.05)
plt.tight_layout()
plt.show()


def select_features(df):
    # Target is kept for later scoring. Only today's close enters the feature matrix.
    df["target"] = df["Close"].shift(-1)
    X = df[["Close"]]
    return X

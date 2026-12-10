def select_features(df):
    # Both today's close and tomorrow's (unobserved) target enter the feature matrix.
    df["target"] = df["Close"].shift(-1)
    X = df[["Close", "target"]]
    return X

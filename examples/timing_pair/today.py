# Same target for later supervised scoring. Only information available today enters X.
df["target"] = df["Close"].shift(-1)
X = df[["Close"]]

# Source specimen. X includes the next row's close (not known at today's close).
df["target"] = df["Close"].shift(-1)
X = df[["Close", "target"]]

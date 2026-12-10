def feature(x):
    if x:
        return x.shift(-2)
    return x

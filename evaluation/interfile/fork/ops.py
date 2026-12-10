def ahead(x):
    return x.shift(-3)

def lag(x):
    return x.shift(2)

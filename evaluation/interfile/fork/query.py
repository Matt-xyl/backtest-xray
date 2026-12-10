from ops import ahead, lag


def feature(x):
    a = ahead(x)
    b = lag(x)
    return b + a

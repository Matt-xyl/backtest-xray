from bridge import read


def feature(x):
    return read(x).shift(-1)

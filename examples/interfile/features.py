def next_bar(close):
    return close.shift(-1)


def previous_bar(close):
    return close.shift(1)

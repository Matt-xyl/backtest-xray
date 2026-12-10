from features import next_bar as ahead
from features import previous_bar as lagged


def leaky(close):
    signal = ahead(close)
    return signal


def causal(close):
    signal = lagged(close)
    return signal

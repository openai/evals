from evals.utils.misc import t


def test_t_formats_durations():
    assert t(None) == "n/a"
    assert t(0.5) == "500.000ms"
    assert t(2.5) == "2.500s"
    assert t(60.0) == "1min0s"
    assert t(125.0) == "2min5s"
    assert t(3600.0) == "60min0s"

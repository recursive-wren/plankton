import numpy as np

from calibration import apply_temperature, fit_temperature
from metrics import top_label_ece


def test_temperature_scaling_calibrates_overconfident_logits():
    rng = np.random.default_rng(0)
    n, k = 4000, 20
    labels = rng.integers(0, k, size=n)
    logits = rng.normal(0, 1, size=(n, k))
    logits[np.arange(n), labels] += 2.0
    logits *= 3.0  # deliberately overconfident
    pred = logits.argmax(1)
    correct = (pred == labels).astype(int)

    conf0 = apply_temperature(logits, 1.0).max(1)
    temperature = fit_temperature(logits, labels)
    conf1 = apply_temperature(logits, temperature).max(1)

    assert temperature > 1.0                                       # overconfident -> T > 1
    assert conf1.mean() < conf0.mean()                             # confidence drops
    assert top_label_ece(conf1, correct) < top_label_ece(conf0, correct)
    assert (apply_temperature(logits, temperature).argmax(1) == pred).all()  # argmax unchanged

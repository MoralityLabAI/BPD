import numpy as np

from forecast import K, law, predict


def test_fit_excludes_larger_ranks():
    e = .01 * K**.5
    e[8:] = .001
    beta, c, pred = law(e)
    np.testing.assert_allclose([beta, c], [.5, .01])
    np.testing.assert_allclose(pred[8:], [.16, .01*np.sqrt(512), .32])
    data = dict(total=np.ones(64), projected=np.tile(e, (64, 1)))
    fit = predict(data)
    np.testing.assert_allclose(fit["beta_ci"], [.5, .5])
    assert predict(dict(total=np.zeros(64))) is None

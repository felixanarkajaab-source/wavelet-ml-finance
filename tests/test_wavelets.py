import numpy as np
import pytest
import pywt

from wmlf import wavelets as wv


@pytest.mark.parametrize("wavelet", ["haar", "db4", "sym8", "coif3"])
@pytest.mark.parametrize("mode", ["symmetric", "periodization", "smooth"])
def test_dwt_idwt_perfect_reconstruction(wavelet, mode):
    x = np.random.default_rng(0).normal(size=(3, 300)).cumsum(axis=-1)
    level = min(4, pywt.dwt_max_level(300, pywt.Wavelet(wavelet).dec_len))
    rec = pywt.waverec(pywt.wavedec(x, wavelet, mode=mode, level=level, axis=-1), wavelet, mode=mode, axis=-1)
    np.testing.assert_allclose(rec[..., :300], x, atol=1e-10)


def test_mra_components_sum_to_signal():
    x = np.random.default_rng(1).normal(size=(4, 256)).cumsum(axis=-1)
    comps = wv.mra(x, "db4", 5)
    assert comps.shape == (6, 4, 256)
    np.testing.assert_allclose(comps.sum(axis=0), x, atol=1e-10)


def test_modwt_is_energy_preserving():
    x = np.random.default_rng(2).normal(size=256)
    coeffs = pywt.swt(x, "db4", level=5, trim_approx=True, norm=True)
    assert np.isclose(sum((c**2).sum() for c in coeffs), (x**2).sum())


def test_white_noise_spectrum_is_flat_and_trend_is_red():
    rng = np.random.default_rng(3)
    white = rng.normal(size=(400, 256))
    white -= white.mean(axis=1, keepdims=True)
    ratio = wv.white_noise_log_ratio(wv.modwt_energy(white, "db4", 5)).mean(axis=0)
    assert np.all(np.abs(ratio[:4]) < 0.1)  # coarsest level is biased down by demeaning
    # AR(1) with strong positive autocorrelation: energy shifts to coarse scales
    ar = np.zeros((400, 256))
    for t in range(1, 256):
        ar[:, t] = 0.6 * ar[:, t - 1] + rng.normal(size=400)
    ar -= ar.mean(axis=1, keepdims=True)
    r_ar = wv.white_noise_log_ratio(wv.modwt_energy(ar, "db4", 5)).mean(axis=0)
    assert r_ar[0] < 0 < r_ar[3]


@pytest.mark.parametrize("rule", ["universal", "bayes"])
def test_denoise_reduces_error(rule):
    rng = np.random.default_rng(4)
    t = np.linspace(0, 1, 512)
    clean = np.sin(2 * np.pi * 3 * t) + 0.5 * (t > 0.6)
    noisy = clean + rng.normal(0, 0.3, t.size)
    den = wv.wavelet_denoise(noisy, "db4", 5, threshold=rule)
    assert np.mean((den - clean) ** 2) < 0.4 * np.mean((noisy - clean) ** 2)


def test_trailing_windows_alignment():
    x = np.arange(10.0)
    w = wv.trailing_windows(x, 4)
    assert w.shape == (7, 4)
    assert w[0, -1] == 3 and w[-1, -1] == 9
    out = wv.align_to_series(w[:, -1], 10, 4)
    assert np.isnan(out[:3]).all() and np.array_equal(out[3:], x[3:])


def test_level_guard():
    with pytest.raises(ValueError):
        wv.wavelet_denoise(np.zeros(64), "db4", 6)
    with pytest.raises(ValueError):
        wv.modwt_energy(np.zeros(100), "db4", 5)


def test_cwt_scalogram_peaks_at_true_period():
    t = np.arange(1024)
    x = np.sin(2 * np.pi * t / 32)
    periods = 2 ** np.linspace(2, 7, 41)
    power, coi = wv.cwt_scalogram(x, periods)
    mid = power[:, 300:700].mean(axis=1)
    assert abs(np.log2(periods[np.argmax(mid)]) - 5) < 0.2
    assert coi[0] < coi[512] and coi.shape == (1024,)

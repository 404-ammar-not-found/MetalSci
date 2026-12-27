"""Smooth two tones with a causal filter before a prime-length transform."""
import numpy as np
import metalsci as ms


t = np.arange(257) / 257
samples = np.sin(2*np.pi*7*t) + 0.4*np.sin(2*np.pi*105*t)
taps = [0.25, 0.5, 0.25]
y = ms.signal.fir(ms.tensor(samples), ms.tensor(taps))
spectrum = ms.fft.fftn(y).numpy()
expected = np.fft.fft(np.convolve(samples, taps)[:257])
np.testing.assert_allclose(spectrum, expected, atol=3e-5, rtol=2e-6)
peak = 1 + np.argmax(abs(spectrum[1:129]))
assert peak == 7
print('dominant frequency:', peak, 'Hz')

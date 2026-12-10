# Acoustic filler detector: voiced, steady-pitch sounds the transcript has no word for (um / uh / erm / mm).
import numpy as np
SR = 16000; HOP = 160; WIN = 640

def _feat(x, i0, i1):
    n = i1 - i0
    idx = np.arange(WIN)[None, :] + HOP * np.arange(i0, i1)[:, None]
    fr = x[idx] * np.hanning(WIN)
    db = 20*np.log10(np.sqrt((fr**2).mean(1)) + 1e-6)
    F = np.fft.rfft(fr, 2*WIN)
    P = np.abs(F)**2
    ac = np.fft.irfft(P)[:, :WIN]
    ac = ac / (ac[:, :1] + 1e-9)
    lo, hi = SR//400, SR//70           # 70-400 Hz pitch range
    seg = ac[:, lo:hi]
    k = seg.argmax(1)
    strength = seg[np.arange(n), k]
    f0 = SR / (k + lo)
    return db, strength, f0

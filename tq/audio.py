# Shared audio helpers: 16 kHz mono wavs in the reference clock, and the level used to mix the mics.
import wave
import numpy as np

SR = 16000


def load_pcm(path, shift_s=0.0):
    """A 16-bit wav as float32, moved into the reference clock (shift_s > 0 pads the start, < 0 drops samples)."""
    w = wave.open(path); assert w.getframerate() == SR and w.getnchannels() == 1, f"{path}: needs 16 kHz mono"
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    n = int(round(shift_s * SR))
    return np.concatenate([np.zeros(n, np.float32), x]) if n > 0 else (x[-n:] if n < 0 else x)


def level(path, kind, fn):
    """fn(the wav's int16 samples as float32) -> per-10 ms level, cached in <wav folder>/check/<wav>.<kind>.<size>.<mtime>.npy:
    reading and measuring an episode's two wavs costs each step 0.35 s, the cache 5 ms. Same values as fn."""
    import os
    st = os.stat(path); d = os.path.join(os.path.dirname(os.path.abspath(path)), "check")
    p = os.path.join(d, f"{os.path.basename(path)}.{kind}.{st.st_size}.{st.st_mtime_ns}.npy")
    try: return np.load(p)
    except (OSError, ValueError): pass
    w = wave.open(path); x = fn(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32))
    tmp = f"{p}.{os.getpid()}.tmp.npy"
    try: os.makedirs(d, exist_ok=True); np.save(tmp, x); os.replace(tmp, p)
    except OSError:   # another step wrote it at the same moment (Windows refuses to replace an open file): fine
        try: os.remove(tmp)
        except OSError: pass
    return x


def db10(path):
    """Level per 10 ms in dBFS (int16 RMS + 1e-3, as the tokens and the bake-off score have always measured it)."""
    def f(x): k = len(x) // 160; return 20 * np.log10(np.sqrt((x[:k * 160].reshape(k, 160) ** 2).mean(1)) + 1e-3) - 20 * np.log10(32768)
    return level(path, "db10", f)


def mix_gain(x):
    """Gain that brings a mic's 99th-percentile level to 0.12, so the mics mix evenly."""
    return 0.12 / max(1e-4, float(np.percentile(np.abs(x[::50]), 99)))

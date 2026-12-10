import wave, numpy as np, json, re, os
HOP=0.01
def load_db(n):   # level per 10 ms of <n>.wav (cached by audio.level)
    import audio; return audio.level(n+".wav","vad",db_of)
def db_of(x):   # level per 10 ms (16 kHz samples on the int16 scale, as float32)
    h=160; k=len(x)//h; r=np.sqrt((x[:k*h].reshape(k,h)**2).mean(1))+1e-3; return 20*np.log10(r/32768)
def runs(v):
    d=np.diff(np.concatenate([[0],v.astype(np.int8),[0]])); return list(zip(np.where(d==1)[0],np.where(d==-1)[0]))
def close(v,n):
    v=v.copy(); r=runs(v)
    for (a,b),(c,_) in zip(r,r[1:]):
        if c-b<n: v[b:c]=True
    return v
def open_(v,n):
    v=v.copy()
    for a,b in runs(v):
        if b-a<n: v[a:b]=False
    return v
def shift(arr, n, fill=-150.0):
    """A mic array -> reference time base. n = that mic's shift in samples/frames: >0 pads the start, <0 drops samples."""
    n = int(n)
    if n >= 0: return np.concatenate([np.full(n, fill, dtype=arr.dtype), arr])
    return arr[-n:]

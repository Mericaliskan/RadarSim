#!/usr/bin/env python3
"""dt32 - 24 GHz CW Doppler + guclendirme karti + 32-bit STM32 zinciri icin
gercek / sentetik veri karsilastirma araci.

Kaynak: DIGITAL_TWIN_32BIT_SPEC.md (2026-11-17). Bolum numaralari (§) o belgeye aittir.

Alt komutlar
  inspect   gercek (veya sentetik) .txt klasorunu tara: format, checksum, grup, kirpilma
  accept    bos ortam: referans ureteci gercek bos grupla (s84) §8 testlerinde karsilastir
  sim2txt   RadarSim CW kosusunu (radar_gpu.npy + applied.json) pipeline formatinda .txt'ye cevir
  human     insan: sim kosulari ile gercek insan grubunu (s02) kalibrasyon/test ayrimiyla karsilastir

Bagimliliklar: Python >= 3.9 ve numpy (scipy GEREKMEZ). matplotlib varsa grafik de cizer.
Unreal icinde: Content/Python/radar_dt32_editor.py bu dosyayi yardimci Python ile calistirir.
"""
import argparse, glob, hashlib, json, math, os, sys
from pathlib import Path
import math as _m
_pk = os.environ.get('DT32_PACKAGES')          # Unreal yardimci Python'u icin ek paket klasoru
if _pk and _pk not in sys.path:
    sys.path.insert(0, _pk)
import numpy as np
_trapz = getattr(np, 'trapezoid', None) or np.trapz

# ----------------------------------------------------------------------------- numpy-yalniz DSP (scipy yok)
def _hann(n):                                   # periyodik Hann (scipy get_window('hann'))
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)


def chebwin(M, at=60.0):
    """scipy.signal.windows.chebwin(M, at, sym=True) ile ayni algoritma."""
    order = M - 1.0
    beta = np.cosh(1.0 / order * np.arccosh(10 ** (abs(at) / 20.)))
    k = np.arange(M) * 1.0
    x = beta * np.cos(np.pi * k / M)
    p = np.zeros(x.shape)
    p[x > 1] = np.cosh(order * np.arccosh(x[x > 1]))
    p[x < -1] = (2 * (M % 2) - 1) * np.cosh(order * np.arccosh(-x[x < -1]))
    p[np.abs(x) <= 1] = np.cos(order * np.arccos(x[np.abs(x) <= 1]))
    if M % 2:
        w = np.real(np.fft.fft(p)); n = (M + 1) // 2; w = w[:n]; w = np.concatenate((w[n - 1:0:-1], w))
    else:
        p = p * np.exp(1.j * np.pi / M * np.r_[0:M]); w = np.real(np.fft.fft(p)); n = M // 2 + 1
        w = np.concatenate((w[n - 1:0:-1], w[1:n]))
    return w / np.max(w)


def _segments(x, nper, step):
    n = (len(x) - nper) // step + 1
    idx = np.arange(nper)[None, :] + step * np.arange(n)[:, None]
    return x[idx]


def _csd(x, y, fs, nper=9600):
    w = _hann(nper)
    X = _segments(x, nper, nper // 2); Y = _segments(y, nper, nper // 2)
    X = np.fft.rfft((X - X.mean(1, keepdims=True)) * w, axis=1)
    Y = np.fft.rfft((Y - Y.mean(1, keepdims=True)) * w, axis=1)
    P = (np.conj(X) * Y).mean(0) / (fs * (w ** 2).sum())
    P[1:-1 if nper % 2 == 0 else None] *= 2
    return np.fft.rfftfreq(nper, 1 / fs), P


def welch_np(x, fs=48000, nper=9600):
    f, P = _csd(x, x, fs, nper)
    return f, P.real


def coherence_np(x, y, fs=48000, nper=9600):
    f, Pxx = _csd(x, x, fs, nper); _, Pyy = _csd(y, y, fs, nper); _, Pxy = _csd(x, y, fs, nper)
    return f, np.abs(Pxy) ** 2 / (Pxx.real * Pyy.real)


def bp_filtfilt_std(x, fs, lo, hi, order=4):
    """4. derece Butterworth bant gecirenin filtfilt'i: genlik |H|^2, sifir faz (FFT ile)."""
    xc = x - x.mean(); X = np.fft.rfft(xc); f = np.fft.rfftfreq(len(xc), 1 / fs)
    wl, wh = [fs / np.pi * np.tan(np.pi * v / fs) for v in (lo, hi)]      # bilineer on-burkme
    fa = fs / np.pi * np.tan(np.pi * np.minimum(f, fs / 2 * 0.999999) / fs)
    f0, B = np.sqrt(wl * wh), wh - wl
    with np.errstate(divide='ignore'):
        u = np.where(fa > 0, (fa ** 2 - f0 ** 2) / (fa * B), np.inf)
    H2 = 1 / (1 + u ** (2 * order))
    return float(np.std(np.fft.irfft(X * H2, len(xc))))


def resample_fft(x, n_out):
    X = np.fft.rfft(x); k = n_out // 2 + 1
    Y = np.zeros(k, complex); m = min(k, len(X)); Y[:m] = X[:m]
    return np.fft.irfft(Y, n_out) * (n_out / len(x))


def ks_2samp_np(a, b):
    a, b = np.sort(a), np.sort(b); allv = np.concatenate([a, b])
    cdf1 = np.searchsorted(a, allv, side='right') / len(a); cdf2 = np.searchsorted(b, allv, side='right') / len(b)
    D = float(np.max(np.abs(cdf1 - cdf2)))
    en = _m.sqrt(len(a) * len(b) / (len(a) + len(b))); lam = (en + 0.12 + 0.11 / en) * D
    p = 2 * sum((-1) ** (j - 1) * _m.exp(-2 * j * j * lam * lam) for j in range(1, 101)) if lam > 0 else 1.0
    return D, float(min(max(p, 0.0), 1.0))

# ----------------------------------------------------------------------------- parametreler (§2, §9)
PSD_TABLE = np.array([
    (5,111.2),(10,114.0),(15,114.6),(20,116.8),(30,117.1),(40,116.6),(50,116.8),(60,116.7),
    (75,116.4),(100,113.9),(125,111.8),(150,110.1),(200,106.9),(250,103.3),(300,100.3),
    (400,96.4),(500,93.1),(700,88.1),(1000,82.4),(1500,76.7),(2000,72.4),(3000,65.6),
    (4000,61.0),(6000,53.9),(8000,49.2),(10000,45.8),(12000,43.6),(14000,42.0),(16000,40.6),
    (18000,39.0),(20000,37.3),(22000,36.1),(23900,35.5)])

P = dict(fs=48000, n=24576, adc_floor_db=37.76, dc_slot1=1.1675e9, dc_slot2_minus_slot1=1.47e6,
         f_hpf=10.39, f_lpf_pole=161.4, comb_f0=999.4,
         comb_amp=[6.11e5,2.26e5,1.21e5,5.89e4,3.73e4,2.63e4,1.54e4,1.16e4,9.07e3,
                   6.17e3,5.05e3,4.14e3,3.09e3,2.38e3,1.85e3,1.42e3,1.08e3,848],
         clip_lo=0, clip_hi=2**31-1)

COH_BANDS = [(1500, 2500), (4000, 8000), (8000, 14000), (14000, 20000), (20000, 24000)]
COH_REF = [0.995, 0.94, 0.63, 0.32, 0.325]          # §3.3 (20-24 kHz: 0.24-0.41 ortasi)

# ----------------------------------------------------------------------------- dosya formati (§3)
def parse_name(path):
    stem = Path(path).stem
    fields = stem.split('-')
    return dict(group=fields[0], nfields=len(fields), fields=fields)


def read_txt(path):
    """-> slot1, slot2 (int64), info. Satir: XXXXXXXX-CC, CC = 8 ASCII kodunun XOR'u."""
    raw = Path(path).read_bytes().replace(b'\r', b'')
    lines = [l for l in raw.split(b'\n') if l]
    bad_shape = sum(1 for l in lines if len(l) != 11 or l[8:9] != b'-')
    good = [l for l in lines if len(l) == 11 and l[8:9] == b'-']
    b = np.frombuffer(b''.join(good), dtype=np.uint8).reshape(-1, 11)
    cs_calc = np.bitwise_xor.reduce(b[:, :8], axis=1)

    def hexval(cols):
        c = cols.astype(np.int64)
        v = np.where(c >= 97, c - 87, np.where(c >= 65, c - 55, c - 48))
        if ((v < 0) | (v > 15)).any():
            raise ValueError(f'{path}: hex disi karakter')
        out = np.zeros(len(c), dtype=np.int64)
        for j in range(c.shape[1]):
            out = out * 16 + v[:, j]
        return out
    word = hexval(b[:, :8])
    cs = hexval(b[:, 9:11])
    words = word.astype(np.uint32).view(np.int32).astype(np.int64)
    info = dict(lines=len(lines), bad_lines=bad_shape, checksum_errors=int((cs != cs_calc).sum()))
    if len(words) % 2:
        words = words[:-1]
        info['odd_line_count'] = True
    return words[0::2], words[1::2], info


def write_txt(path, s1, s2):
    x = np.empty(2 * len(s1), dtype=np.int64); x[0::2] = s1; x[1::2] = s2
    u = (x & 0xFFFFFFFF).astype(np.uint64)
    hexs = np.char.upper(np.char.zfill(np.char.mod('%x', u), 8))
    b = np.frombuffer(''.join(hexs.tolist()).encode(), dtype=np.uint8).reshape(-1, 8)
    cs = np.bitwise_xor.reduce(b, axis=1)
    lines = [h + '-%02X' % c for h, c in zip(hexs.tolist(), cs.tolist())]
    Path(path).write_text('\n'.join(lines) + '\n', newline='\n')


def list_files(src, group=None, nfields=3):
    paths = sorted(glob.glob(os.path.join(src, '**', '*.txt'), recursive=True)) if os.path.isdir(src) \
        else sorted(glob.glob(src))
    out = []
    for p in paths:
        m = parse_name(p)
        if group and m['group'].lower() != group.lower():
            continue
        if nfields and m['nfields'] != nfields:
            continue
        out.append(p)
    return out

# ----------------------------------------------------------------------------- zincir modeli (§4)
def amp_filter(x, p=P, pad=None):
    """Guclendirme karti H(s) = s/(s+wh) * wp^2/(s+wp)^2, nedensel ve fazli; surekli zaman dizisine
    FFT ile uygulanir (sona sifir eklenerek dairesel sarmalama onlenir)."""
    fs = p['fs']; n = len(x); pad = int(fs) if pad is None else pad
    N = n + pad; f = np.fft.rfftfreq(N, 1 / fs); s_ = 2j * np.pi * f
    wh, wp = 2 * np.pi * p['f_hpf'], 2 * np.pi * p['f_lpf_pole']
    H = s_ / (s_ + wh) * wp ** 2 / (s_ + wp) ** 2
    return np.fft.irfft(np.fft.rfft(x, N) * H, N)[:n]


def H2(f, p=P):
    return (1 / (1 + (f / p['f_lpf_pole']) ** 2)) ** 2 * ((f / p['f_hpf']) ** 2 / (1 + (f / p['f_hpf']) ** 2))


def _shaped(S, n, fs, rng):
    return np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * np.sqrt(S * fs / 2), n)


def synth(target=None, p=P, seed=None, target_filtered=False):
    """§9 referans ureteci. target: hedef (count). target_filtered=True ise H zaten uygulanmis kabul edilir."""
    rng = np.random.default_rng(seed); fs, n = p['fs'], p['n']
    f = np.fft.rfftfreq(n, 1 / fs); fq = np.maximum(f, PSD_TABLE[0, 0])
    S_tot = 10 ** (np.interp(np.log10(fq), np.log10(PSD_TABLE[:, 0]), PSD_TABLE[:, 1]) / 10)
    C = 10 ** (p['adc_floor_db'] / 10)
    S_com = np.maximum(S_tot - C, 0.05 * S_tot); S_com[0] = 0
    com = _shaped(S_com, n, fs, rng)
    if target is not None:
        if target_filtered:
            com += np.asarray(target, float)[:n]
        else:
            com += np.fft.irfft(np.fft.rfft(target, n) * np.sqrt(H2(np.maximum(f, 1e-3), p)), n)
    t = np.arange(n) / fs
    for k, a in enumerate(p['comb_amp'], 1):
        com += a * np.cos(2 * np.pi * k * p['comb_f0'] * t + rng.uniform(0, 2 * np.pi))
    Sa = np.full_like(f, C); Sa[0] = 0
    s1 = p['dc_slot1'] + com + _shaped(Sa, n, fs, rng)
    s2 = p['dc_slot1'] + p['dc_slot2_minus_slot1'] + com + _shaped(Sa, n, fs, rng)
    cl = lambda s: np.clip(np.round(s), p['clip_lo'], p['clip_hi']).astype(np.int64)
    return cl(s1), cl(s2)

# ----------------------------------------------------------------------------- metrikler (§8)
def band_std(x, fs=48000, lo=75, hi=500):
    return bp_filtfilt_std(np.asarray(x, float), fs, lo, hi)


def welch(x, fs=48000):
    return welch_np(np.asarray(x, float) - np.mean(x), fs)


def psd_at_table(f, Pxx, f0=999.4, freqs=PSD_TABLE[:, 0]):
    """Tarak (k*f0) ve 50 Hz cizgileri maskelenip, tablo frekansi cevresinde ortalama (yansiz) PSD, dB."""
    mask = np.ones_like(f, bool)
    for k in range(1, 25):
        mask &= np.abs(f - k * f0) > 12
    mask &= np.abs(f - 50) > 6
    out = []
    for fc in freqs:
        w = max(6.0, 0.05 * fc)
        sel = mask & (np.abs(f - fc) <= w)
        if not sel.any():
            sel = np.abs(f - fc) <= w
        out.append(10 * np.log10(np.mean(Pxx[sel])))
    return np.array(out)


def comb_amps(x, fs=48000, f0=999.4, kmax=18):
    n = len(x); t = np.arange(n) / fs; xc = x - x.mean()
    grid = np.arange(f0 - 1.0, f0 + 1.0, 0.01)
    pw = [abs(np.dot(xc, np.exp(-2j * np.pi * g * t))) for g in grid]
    f0e = float(grid[int(np.argmax(pw))])
    amps = [2 * abs(np.dot(xc, np.exp(-2j * np.pi * k * f0e * t))) / n for k in range(1, kmax + 1)]
    return f0e, np.array(amps)


def coherence_bands(x1, x2, fs=48000, f0=999.4):
    f, C = coherence_np(x1 - x1.mean(), x2 - x2.mean(), fs)
    out = []
    for lo, hi in COH_BANDS:
        sel = (f >= lo) & (f < hi)
        for k in range(1, 25):
            sel &= np.abs(f - k * f0) > 12
        out.append(float(np.mean(C[sel])))
    return out


def empty_metrics(s1, s2, p=P):
    x1, x2 = s1.astype(float), s2.astype(float)
    f, Pxx = welch(x1)
    f0e, amps = comb_amps(x1)
    return dict(lines=2 * len(s1), dc1=float(x1.mean()), dc1_minus_dc2=float(x1.mean() - x2.mean()),
                std_75_500=band_std(x1), psd_db=psd_at_table(f, Pxx).tolist(),
                coh=coherence_bands(x1, x2), comb_f0=f0e, comb_amp=amps.tolist(),
                min=float(x1.min()), max=float(x1.max()),
                clip_hi=int((s1 >= p['clip_hi']).sum() + (s2 >= p['clip_hi']).sum()),
                clip_lo=int((s1 <= p['clip_lo']).sum() + (s2 <= p['clip_lo']).sum()),
                zero_words=int((s1 == 0).sum() + (s2 == 0).sum()))


def _med(rows, key):
    return np.median(np.array([r[key] for r in rows], float), axis=0)


def acceptance(real_rows, sim_rows, sim_checksum_ok=True):
    """§8 tablosu: gercek ve sentetik dosyalarin medyanlari karsilastirilir."""
    fr = PSD_TABLE[:, 0]
    R, S = {}, {}
    for k in ['dc1', 'dc1_minus_dc2', 'std_75_500', 'psd_db', 'coh', 'comb_amp', 'min', 'max']:
        R[k], S[k] = _med(real_rows, k), _med(sim_rows, k)
    tests = []
    def add(no, name, real, sim, ok, note=''):
        tests.append(dict(no=no, metric=name, real=real, sim=sim, ok=bool(ok), note=note))
    add(1, 'Checksum', 'gercekte hata: %d' % sum(r.get('checksum_errors', 0) for r in real_rows),
        'sim hata: 0' if sim_checksum_ok else 'HATA', sim_checksum_ok)
    add(2, 'Satir sayisi', sorted({r['lines'] for r in real_rows}), sorted({r['lines'] for r in sim_rows}),
        {r['lines'] for r in sim_rows} <= {r['lines'] for r in real_rows})
    add(3, 'DC slot1', '%.4g' % R['dc1'], '%.4g' % S['dc1'], abs(S['dc1'] / R['dc1'] - 1) <= 0.01, '±1 %')
    add(4, 'DC slot1 - slot2', '%.4g' % R['dc1_minus_dc2'], '%.4g' % S['dc1_minus_dc2'],
        abs(S['dc1_minus_dc2'] / R['dc1_minus_dc2'] - 1) <= 0.10, '±10 %')
    add(5, 'std 75-500 Hz', '%.4g' % R['std_75_500'], '%.4g' % S['std_75_500'],
        abs(S['std_75_500'] / R['std_75_500'] - 1) <= 0.10, '±10 %')
    d = S['psd_db'] - R['psd_db']
    lo = (fr >= 10) & (fr <= 3000); hi = fr > 3000
    add(6, 'PSD 10-3000 Hz', 'tablo', 'max |fark| %.2f dB' % np.abs(d[lo]).max(), np.abs(d[lo]).max() <= 2, '±2 dB')
    add(7, 'PSD 3-24 kHz', 'tablo', 'max |fark| %.2f dB' % np.abs(d[hi]).max(), np.abs(d[hi]).max() <= 3, '±3 dB')
    dc = np.abs(S['coh'] - R['coh'])
    add(8, 'Slot koheransi', np.round(R['coh'], 3).tolist(), np.round(S['coh'], 3).tolist(), dc.max() <= 0.1, '±0.1')
    dk = 20 * np.log10(S['comb_amp'][:6] / R['comb_amp'][:6])
    add(9, 'Tarak k=1..6', np.round(R['comb_amp'][:6]).tolist(), 'max |fark| %.2f dB' % np.abs(dk).max(),
        np.abs(dk).max() <= 3, '±3 dB')
    add(10, 'min / max', '%.4g / %.4g' % (R['min'], R['max']), '%.4g / %.4g' % (S['min'], S['max']),
        abs(S['min'] / R['min'] - 1) <= 0.02 and abs(S['max'] / R['max'] - 1) <= 0.02, '±2 %')
    rc = sum(r['clip_hi'] + r['clip_lo'] for r in real_rows); sc = sum(r['clip_hi'] + r['clip_lo'] for r in sim_rows)
    add(11, 'Kirpilma', rc, sc, sc == 0 if rc == 0 else True)
    return tests, dict(freqs=fr.tolist(), real_psd=R['psd_db'].tolist(), sim_psd=S['psd_db'].tolist())

# ----------------------------------------------------------------------------- insan ozellikleri
def spectrogram(x, fs=48000):
    """Pipeline STFT'si (§7): 2400 ornek chebwin 60 dB, 1800 ortusme, nfft 48000 (1 Hz)."""
    win = chebwin(2400, 60)
    seg = _segments(np.asarray(x, float) - np.mean(x), 2400, 600)
    Z = np.fft.rfft(seg * win, n=48000, axis=1).T / win.sum()
    f = np.fft.rfftfreq(48000, 1 / fs); t = (np.arange(seg.shape[0]) * 600 + 1200) / fs
    return f, t, np.abs(Z) ** 2


FEATURES = ['std_75_500_db', 'bp_75_500_db', 'bp_10_75_db', 'bp_500_1000_db', 'centroid_hz', 'centroid_std_hz',
            'fup_med_hz', 'fup_p90_hz', 'fpeak_med_hz', 'entropy', 'frame_energy_cv']


def human_features(s1, fs=48000):
    x = s1.astype(float)
    f, t, Z = spectrogram(x, fs)
    sel = (f >= 20) & (f <= 600)
    Zs = Z[sel]; fs_ = f[sel]
    tot = Zs.sum(axis=0) + 1e-30
    cen = (fs_[:, None] * Zs).sum(axis=0) / tot
    fup = []
    for j in range(Zs.shape[1]):
        col = Zs[:, j]; thr = col.max() * 10 ** (-20 / 10)
        idx = np.where(col > thr)[0]
        fup.append(fs_[idx[-1]] if len(idx) else 0.0)
    fup = np.array(fup)
    fpk = fs_[Zs.argmax(axis=0)]
    pn = Zs / tot; ent = float(np.mean(-(pn * np.log(pn + 1e-30)).sum(axis=0) / np.log(len(fs_))))
    fw, Pw = welch(x)
    bp = lambda lo, hi: 10 * np.log10(_trapz(Pw[(fw >= lo) & (fw < hi)], fw[(fw >= lo) & (fw < hi)]))
    e = tot
    return dict(std_75_500_db=20 * np.log10(band_std(x)), bp_75_500_db=bp(75, 500), bp_10_75_db=bp(10, 75),
                bp_500_1000_db=bp(500, 990), centroid_hz=float(np.median(cen)), centroid_std_hz=float(np.std(cen)),
                fup_med_hz=float(np.median(fup)), fup_p90_hz=float(np.percentile(fup, 90)),
                fpeak_med_hz=float(np.median(fpk)), entropy=ent, frame_energy_cv=float(np.std(e) / np.mean(e)))


def psd_curve(s1, fmax=1000):
    f, Pxx = welch(s1.astype(float))
    sel = (f >= 5) & (f <= fmax)
    return f[sel], 10 * np.log10(Pxx[sel])

# ----------------------------------------------------------------------------- ayirici (gercek mi sentetik mi)
def _auc(y, s):
    order = np.argsort(s); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    # esit skorlar icin ortalama sira
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r); r = (sums / cnt)[inv]
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _logreg(X, y, lam=1.0, it=500, lr=0.1):
    w = np.zeros(X.shape[1]); b = 0.0
    for _ in range(it):
        z = 1 / (1 + np.exp(-(X @ w + b)))
        g = X.T @ (z - y) / len(y) + lam * w / len(y); gb = np.mean(z - y)
        w -= lr * g; b -= lr * gb
    return w, b


def domain_auc(Xr, Xs, folds=5, seed=0):
    X = np.vstack([Xr, Xs]); y = np.r_[np.zeros(len(Xr)), np.ones(len(Xs))]
    rng = np.random.default_rng(seed)
    idx = np.r_[rng.permutation(np.where(y == 0)[0]), rng.permutation(np.where(y == 1)[0])]
    fold = np.empty(len(y), int)
    for cls in (0, 1):
        ii = [i for i in idx if y[i] == cls]
        for j, i in enumerate(ii):
            fold[i] = j % folds
    score = np.zeros(len(y))
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        w, b = _logreg((X[tr] - mu) / sd, y[tr])
        score[te] = (X[te] - mu) / sd @ w + b
    return _auc(y, score)

# ----------------------------------------------------------------------------- RadarSim CW -> 48 kHz
def load_cw_run(run_dir, channel='real', allow_fmcw=False):
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / 'applied.json').read_text(encoding='utf-8'))
    rtype = meta.get('radar_type', 'fmcw')
    if rtype != 'cw' and not allow_fmcw:
        raise ValueError(f'{run_dir}: radar_type={rtype}. Bu arac CW kosusu bekler (bkz. KOMUT_3).')
    fs_in = float(meta['sample_rate_hz']); ns = int(meta['samples']); dt = float(meta['interval_s'])
    if abs(ns / fs_in - dt) > 1e-9:
        raise ValueError(f'{run_dir}: bloklar bitisik degil (samples/fs={ns/fs_in}, interval={dt}); surekli sinyal kurulamaz')
    a = np.load(run_dir / 'radar_gpu.npy', mmap_mode='r')
    if a.shape[1] != ns:
        raise ValueError(f'{run_dir}: radar_gpu.npy sekli {a.shape}, samples={ns}')
    # Faz surekliligi: blok sinirindaki faz sicramasi (rad) = sinirdaki faz adimi - beklenen tek ornek adimi.
    # (Eski oran olcutu, 2 MHz'te blok ici kestirim hatasi ~0 oldugu icin zararsiz mrad sicramalarda da 1e4 veriyordu.)
    i = np.arange(0, a.shape[0] - 1, max(1, a.shape[0] // 2000))
    step_b = np.angle(a[i + 1, 0] * np.conj(a[i, -1])); step_1 = np.angle(a[i, -1] * np.conj(a[i, -2]))
    jump = np.abs(np.angle(np.exp(1j * (step_b - step_1))))
    jump_rad = float(np.median(jump))
    rot = float(np.median(np.abs(np.angle(a[i, -1] * np.conj(a[i, 0])))))      # bir blok icindeki faz donusu
    pred_b = 2 * a[i, -1] - a[i, -2]; err_b = np.abs(a[i + 1, 0] - pred_b)
    pred_w = 2 * a[i, ns // 2] - a[i, ns // 2 - 1]; err_w = np.abs(a[i, ns // 2 + 1] - pred_w)
    cont = float(np.median(err_b) / (np.median(err_w) + 1e-30))
    z = np.asarray(a).reshape(-1)
    x = z.real if channel == 'real' else z.imag
    n_out = int(round(len(x) * 48000 / fs_in))
    x48 = resample_fft(x.astype(np.float64), n_out)
    info = dict(run=str(run_dir), radar_type=rtype, carrier_hz=meta.get('carrier_hz'), fs_in=fs_in,
                blocks=int(a.shape[0]), duration_s=a.shape[0] * dt, continuity_ratio=cont,
                continuity_jump_rad=jump_rad, block_rotation_rad=rot, continuity_ok=jump_rad < 0.05, root_motion=meta.get('root_motion'),
                source_sha256=meta.get('source_sha256'), motion_enabled=bool(meta.get('motion', {}).get('enabled')))
    return x48, info


def sim_to_files(x48, gain, p=P, seed=0):
    """Hedef (sim birimi, 48 kHz) -> kazanc -> kart H(f) (nedensel, surekli) -> dosya dilimleri -> gurultu+DC+kirpma."""
    y = amp_filter(gain * np.asarray(x48, float), p)
    n = p['n']; out = []
    for j in range(len(y) // n):
        s1, s2 = synth(y[j * n:(j + 1) * n], p, seed=seed + j, target_filtered=True)
        out.append((s1, s2))
    return out


def target_band_std(x48, p=P):
    y = amp_filter(np.asarray(x48, float), p); n = p['n']
    return np.array([band_std(y[j * n:(j + 1) * n]) for j in range(len(y) // n)])

# ----------------------------------------------------------------------------- komutlar
def _dump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding='utf-8')


def cmd_inspect(a):
    paths = list_files(a.src, a.group, nfields=None)
    groups = {}
    for pth in paths:
        m = parse_name(pth); key = (m['group'], m['nfields'])
        g = groups.setdefault(key, dict(files=0, lines=set(), checksum_errors=0, clip_hi=0, clip_lo=0, zero_words=0, dc=[]))
        g['files'] += 1
        if g['files'] > a.max_per_group:
            continue
        s1, s2, info = read_txt(pth)
        g['lines'].add(info['lines']); g['checksum_errors'] += info['checksum_errors'] + info['bad_lines']
        g['clip_hi'] += int((s1 >= P['clip_hi']).sum()); g['clip_lo'] += int((s1 <= 0).sum())
        g['zero_words'] += int((s1 == 0).sum()); g['dc'].append(float(s1.mean()))
    rows = []
    print('%-6s %3s %6s %-14s %6s %8s %8s %10s' % ('grup', 'alan', 'dosya', 'satir', 'cs_hata', 'kirp_ust', 'sifir', 'DC_medyan'))
    for (gname, nf), g in sorted(groups.items()):
        r = dict(group=gname, nfields=nf, files=g['files'], lines=sorted(g['lines']), checksum_errors=g['checksum_errors'],
                 clip_hi=g['clip_hi'], zero_words=g['zero_words'], dc_median=float(np.median(g['dc'])) if g['dc'] else None)
        rows.append(r)
        print('%-6s %3d %6d %-14s %6d %8d %8d %10.4g' % (gname, nf, g['files'], r['lines'], g['checksum_errors'],
                                                        g['clip_hi'], g['zero_words'], r['dc_median'] or 0))
    if a.out:
        _dump(rows, a.out)


def cmd_accept(a):
    real = list_files(a.real, a.group, nfields=3)[: a.max_files]
    if len(real) < 8:
        sys.exit(f'En az 8 temiz ({a.group}, 3 alanli) dosya gerekli, bulundu: {len(real)}')
    rows = []
    for pth in real:
        s1, s2, info = read_txt(pth)
        r = empty_metrics(s1, s2); r['checksum_errors'] = info['checksum_errors']; r['file'] = Path(pth).name
        rows.append(r)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sim_rows, cs_ok = [], True
    for j in range(a.n_sim):
        s1, s2 = synth(seed=1000 + j)
        fn = out / f'sim84-{0x10000000 + j * 512:08X}-{0x10000000 + j * 512 + 511:08X}.txt'
        write_txt(fn, s1, s2)
        r1, r2, info = read_txt(fn)            # yazilani geri oku: format + checksum gidis-donus
        cs_ok &= info['checksum_errors'] == 0 and np.array_equal(r1, s1) and np.array_equal(r2, s2)
        sim_rows.append(empty_metrics(r1, r2))
        if not a.keep:
            fn.unlink()
    tests, curves = acceptance(rows, sim_rows, cs_ok)
    _dump(dict(group=a.group, real_files=len(rows), sim_files=len(sim_rows), tests=tests, curves=curves,
               real_per_file=rows), out / 'accept.json')
    md = [f'# Bos ortam kabul testi ({a.group}, {len(rows)} gercek / {len(sim_rows)} sentetik dosya)', '',
          '| # | Metrik | Gercek | Sentetik | Tolerans | Sonuc |', '|---|---|---|---|---|---|']
    for t in tests:
        md.append(f"| {t['no']} | {t['metric']} | {t['real']} | {t['sim']} | {t['note']} | {'GECTI' if t['ok'] else 'KALDI'} |")
    md += ['', '## PSD (dB(count²/Hz)), spesifikasyon tablosu / gercek medyan / sentetik medyan', '',
           '| f (Hz) | tablo | gercek | sentetik |', '|---|---|---|---|']
    for fq, tb, r, s in zip(curves['freqs'], PSD_TABLE[:, 1], curves['real_psd'], curves['sim_psd']):
        md.append(f'| {fq:g} | {tb:.1f} | {r:.1f} | {s:.1f} |')
    (out / 'accept.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md[:15]))
    _plot_psd(curves, out / 'accept_psd.png')


def _plot_psd(c, path):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(c['freqs'], PSD_TABLE[:, 1], 'k:', label='spesifikasyon tablosu')
    ax.semilogx(c['freqs'], c['real_psd'], 'o-', label='gercek (medyan)')
    ax.semilogx(c['freqs'], c['sim_psd'], 's--', label='sentetik (medyan)')
    ax.set_xlabel('f (Hz)'); ax.set_ylabel('dB(count²/Hz)'); ax.grid(True, which='both', alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def cmd_sim2txt(a):
    x48, info = load_cw_run(a.run, a.channel)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    files = sim_to_files(x48, a.gain, seed=a.seed)
    tag = int(hashlib.sha1(str(a.run).encode()).hexdigest()[:6], 16) << 4
    for j, (s1, s2) in enumerate(files):
        t0 = (tag + j * 512) & 0xFFFFFFFF
        write_txt(out / f'{a.group}-{t0:08X}-{(t0 + 511) & 0xFFFFFFFF:08X}.txt', s1, s2)
    info.update(gain=a.gain, files=len(files), group=a.group)
    _dump(info, out / f'{a.group}_sim2txt_info.json')
    print(json.dumps(info, indent=2, default=float))


def cmd_human(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    real = list_files(a.real, a.group, nfields=a.nfields)
    if len(real) < 10:
        sys.exit(f'{a.group}: en az 10 dosya gerekli, bulundu {len(real)}')
    real = real[: a.max_files]
    half = len(real) // 2                     # zaman damgasina gore sirali: ilk yari kalibrasyon, ikinci yari test
    cal, test = real[:half], real[half:]

    def load(paths):
        rows, feats, curves, clip = [], [], [], 0
        for pth in paths:
            s1, s2, info = read_txt(pth)
            clip += int((s1 >= P['clip_hi']).sum() + (s1 <= P['clip_lo']).sum())
            feats.append(human_features(s1)); curves.append(psd_curve(s1)[1])
        return feats, np.array(curves), clip
    f_cal, c_cal, clip_cal = load(cal)
    f_test, c_test, clip_test = load(test)
    fgrid = psd_curve(read_txt(real[0])[0])[0]

    runs = [r for pat in a.sim for r in sorted(glob.glob(pat))]
    if not runs:
        sys.exit('Sim kosu klasoru bulunamadi (--sim)')
    sims, infos = [], []
    for r in runs:
        x48, info = load_cw_run(r, a.channel); sims.append(x48); infos.append(info)
        if not info['continuity_ok']:
            print(f"UYARI {r}: blok sinirinda faz sicramasi {info['continuity_jump_rad']:.3f} rad (esik 0.05)")

    # kalibrasyon: kalibrasyon yarisinin medyan 75-500 std'sine esitle (gurultu gucu cikarilarak)
    real_std_cal = np.median([10 ** (f['std_75_500_db'] / 20) for f in f_cal])
    noise_std = np.median([band_std(synth(seed=500 + j)[0].astype(float)) for j in range(16)])
    sig_std = np.median(np.concatenate([target_band_std(x) for x in sims]))
    need = real_std_cal ** 2 - noise_std ** 2
    if need <= 0:
        print('UYARI: gercek insan 75-500 Hz gucu bos ortam gurultusunden buyuk degil; kalibrasyon anlamsiz')
    gain = float(math.sqrt(max(need, 0)) / sig_std) if sig_std > 0 else 0.0
    if a.gain:
        gain = a.gain

    sim_dir = out / 'sim_txt'; sim_dir.mkdir(exist_ok=True)
    f_sim, c_sim, clip_sim = [], [], 0
    for k, (x48, r) in enumerate(zip(sims, runs)):
        for j, (s1, s2) in enumerate(sim_to_files(x48, gain, seed=10000 * (k + 1))):
            t0 = 0x20000000 + k * 0x100000 + j * 512
            fn = sim_dir / f'{a.sim_group}-{t0:08X}-{t0 + 511:08X}.txt'
            write_txt(fn, s1, s2)
            clip_sim += int((s1 >= P['clip_hi']).sum() + (s1 <= P['clip_lo']).sum())
            f_sim.append(human_features(s1)); c_sim.append(psd_curve(s1)[1])
    c_sim = np.array(c_sim)

    def mat(F): return np.array([[f[k] for k in FEATURES] for f in F])
    Xc, Xt, Xs = mat(f_cal), mat(f_test), mat(f_sim)
    feat_rows = []
    for i, k in enumerate(FEATURES):
        ks_d, ks_p = ks_2samp_np(Xt[:, i], Xs[:, i])
        feat_rows.append(dict(feature=k, real_cal_med=float(np.median(Xc[:, i])), real_test_med=float(np.median(Xt[:, i])),
                              real_test_iqr=[float(np.percentile(Xt[:, i], 25)), float(np.percentile(Xt[:, i], 75))],
                              sim_med=float(np.median(Xs[:, i])),
                              sim_iqr=[float(np.percentile(Xs[:, i], 25)), float(np.percentile(Xs[:, i], 75))],
                              ks_test_vs_sim=ks_d, ks_p=ks_p,
                              ks_cal_vs_test=ks_2samp_np(Xc[:, i], Xt[:, i])[0]))
    auc_sim = domain_auc(Xt, Xs) if len(Xs) >= 5 else None
    auc_ref = domain_auc(Xc, Xt) if min(len(Xc), len(Xt)) >= 5 else None   # gercek-gercek tabani
    dpsd = np.median(c_sim, 0) - np.median(c_test, 0)
    bands = [(10, 75), (75, 200), (200, 500), (500, 1000)]
    psd_rows = [dict(band=f'{lo}-{hi} Hz', median_diff_db=float(np.median(dpsd[(fgrid >= lo) & (fgrid < hi)])))
                for lo, hi in bands]
    rep = dict(real_group=a.group, real_files=len(real), cal_files=len(cal), test_files=len(test),
               sim_runs=infos, sim_files=len(f_sim), gain=gain, gain_fixed=bool(a.gain),
               real_std_cal=real_std_cal, noise_std=noise_std, sim_sig_std=sig_std,
               clipping=dict(real_cal=clip_cal, real_test=clip_test, sim=clip_sim),
               domain_auc_test_vs_sim=auc_sim, domain_auc_cal_vs_test=auc_ref, features=feat_rows, psd_bands=psd_rows)
    _dump(rep, out / 'human_report.json')
    _human_md(rep, out / 'human_report.md')
    _plot_human(fgrid, c_cal, c_test, c_sim, Xt, Xs, out)
    print((out / 'human_report.md').read_text(encoding='utf-8'))


def _human_md(r, path):
    L = [f"# Insan karsilastirmasi: gercek {r['real_group']} vs RadarSim CW", '',
         f"- Gercek: {r['real_files']} dosya (kalibrasyon {r['cal_files']} = ilk yari, test {r['test_files']} = ikinci yari, ada gore sirali)",
         f"- Sentetik: {len(r['sim_runs'])} kosu -> {r['sim_files']} dosya; kazanc {r['gain']:.4g} count/sim-birim"
         + (' (elle verildi)' if r['gain_fixed'] else ' (kalibrasyon yarisinda 75-500 Hz std medyanina esitlendi)'),
         f"- Kirpilma (ornek): gercek kal {r['clipping']['real_cal']}, gercek test {r['clipping']['real_test']}, sentetik {r['clipping']['sim']}",
         f"- Ayirici AUC (gercek test vs sentetik): **{r['domain_auc_test_vs_sim']}**  | taban (gercek kal vs gercek test): {r['domain_auc_cal_vs_test']}",
         '  - 0.5 = ayirt edilemez. Sentetik AUC, gercek-gercek tabanina ne kadar yakinsa o kadar iyi.', '']
    for s in r['sim_runs']:
        L.append(f"- Kosu `{Path(s['run']).name}`: {s['duration_s']:.2f} s, tasiyici {s['carrier_hz']}, yaklasma {'acik' if s['motion_enabled'] else 'KAPALI'}, "
                 f"blok siniri faz sicramasi {s.get('continuity_jump_rad', float('nan')):.4f} rad, blok ici donus {s.get('block_rotation_rad', float('nan')):.3f} rad ({'tamam' if s['continuity_ok'] else 'SUPHELI'})")
    L += ['', '## Ozellikler (dosya basina; medyan [IQR])', '',
          '| Ozellik | Gercek kal | Gercek test | Sentetik | KS test-sim | KS kal-test |', '|---|---|---|---|---|---|']
    for f in r['features']:
        L.append(f"| {f['feature']} | {f['real_cal_med']:.4g} | {f['real_test_med']:.4g} [{f['real_test_iqr'][0]:.4g}, {f['real_test_iqr'][1]:.4g}] | "
                 f"{f['sim_med']:.4g} [{f['sim_iqr'][0]:.4g}, {f['sim_iqr'][1]:.4g}] | {f['ks_test_vs_sim']:.2f} | {f['ks_cal_vs_test']:.2f} |")
    L += ['', '## PSD farki (sentetik − gercek test, medyan, dB)', '', '| Bant | Fark |', '|---|---|']
    L += [f"| {b['band']} | {b['median_diff_db']:+.1f} |" for b in r['psd_bands']]
    L += ['', 'Not: std_75_500 kalibrasyonla esitlendigi icin sinama degeri tasimaz; digerleri bagimsiz sinamadir.']
    Path(path).write_text('\n'.join(L) + '\n', encoding='utf-8')


def _plot_human(fgrid, c_cal, c_test, c_sim, Xt, Xs, out):
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, lab in [(c_cal, 'gercek kal'), (c_test, 'gercek test'), (c_sim, 'sentetik')]:
        m = np.median(c, 0); lo, hi = np.percentile(c, [25, 75], 0)
        ax.semilogx(fgrid, m, label=lab); ax.fill_between(fgrid, lo, hi, alpha=.2)
    ax.set_xlabel('f (Hz)'); ax.set_ylabel('dB(count²/Hz)'); ax.grid(True, which='both', alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out / 'human_psd.png', dpi=130); plt.close(fig)
    n = len(FEATURES); fig, axs = plt.subplots(3, 4, figsize=(12, 8)); axs = axs.ravel()
    for i, k in enumerate(FEATURES):
        b = np.histogram_bin_edges(np.r_[Xt[:, i], Xs[:, i]], 20)
        axs[i].hist(Xt[:, i], b, alpha=.5, density=True, label='gercek test'); axs[i].hist(Xs[:, i], b, alpha=.5, density=True, label='sentetik')
        axs[i].set_title(k, fontsize=9)
    axs[0].legend(fontsize=8)
    for j in range(n, len(axs)): axs[j].axis('off')
    fig.tight_layout(); fig.savefig(out / 'human_features.png', dpi=110); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('inspect'); s.add_argument('src'); s.add_argument('--group'); s.add_argument('--max-per-group', type=int, default=50)
    s.add_argument('--out'); s.set_defaults(fn=cmd_inspect)
    s = sp.add_parser('accept'); s.add_argument('real'); s.add_argument('--group', default='s84'); s.add_argument('--n-sim', type=int, default=16)
    s.add_argument('--max-files', type=int, default=64); s.add_argument('--out', default='dt32_accept'); s.add_argument('--keep', action='store_true')
    s.set_defaults(fn=cmd_accept)
    s = sp.add_parser('sim2txt'); s.add_argument('run'); s.add_argument('--gain', type=float, required=True)
    s.add_argument('--group', default='z02'); s.add_argument('--out', default='dt32_sim'); s.add_argument('--seed', type=int, default=0)
    s.add_argument('--channel', choices=['real', 'imag'], default='real'); s.set_defaults(fn=cmd_sim2txt)
    s = sp.add_parser('human'); s.add_argument('real'); s.add_argument('--sim', nargs='+', required=True)
    s.add_argument('--group', default='s02'); s.add_argument('--sim-group', default='z02'); s.add_argument('--nfields', type=int, default=3)
    s.add_argument('--max-files', type=int, default=400); s.add_argument('--gain', type=float); s.add_argument('--channel', choices=['real', 'imag'], default='real')
    s.add_argument('--out', default='dt32_human'); s.set_defaults(fn=cmd_human)
    a = ap.parse_args(argv); a.fn(a)


if __name__ == '__main__':
    main()

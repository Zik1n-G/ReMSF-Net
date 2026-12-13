from __future__ import annotations
import math
import numpy as np
IIR_V1_THRESHOLDS = {'p2p_max': 1800, 'zero_crossings_max': 240, 'weak_p2p_min': 30, 'max_flat_ratio': float(np.float32(0.98)), 'max_step': 500, 'min_baseline_ratio': float(np.float32(0.0)), 'max_powerline_ratio': float(np.float32(0.35)), 'max_hf_ratio': float(np.float32(0.3)), 'min_qrs_ratio': float(np.float32(0.35)), 'min_kurtosis': float(np.float32(3.5)), 'max_kurtosis': float(np.float32(60.0)), 'min_bsqi': float(np.float32(0.65)), 'min_qrs_correlation': float(np.float32(0.62)), 'min_block_variance_ratio': float(np.float32(0.01)), 'enforce_morphology': False}
DEFAULT_THRESHOLDS = IIR_V1_THRESHOLDS
WINDOW_SAMPLES = 720
ANALYSIS_SAMPLES = 3600
MAX_PEAKS = 48
_POLY_CACHE = {}
_HALF_QRS = 32
_TEMPLATE_LEN = 65
_FS_F32 = np.float32(360.0)
_PI_F32 = np.float32(3.141592653589793)
_Q_BUTTER_F32 = np.float32(0.70710678118)
ADS1292R_INPUT_HZ = 500
ADS1292R_OUTPUT_HZ = 360
ADS1292R_RAIL_LIMIT_CODE = 8304721
SQI_RECOVERY_RAW_SAMPLES = 500
REASON_CODE_MAP = {'ok': 'OK', 'weak-signal': 'WEAK_SIGNAL', 'clipped': 'CLIPPED', 'motion-artifact': 'MOTION_ARTIFACT', 'powerline': 'POWERLINE_50HZ', 'emg-noise': 'HF_EMG_NOISE', 'baseline-drift': 'BASELINE_DRIFT', 'morphology': 'MORPHOLOGY_REJECT', 'invalid': 'INVALID'}

def _c_roundf_arr(x_f32: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x_f32, dtype=np.float32).astype(np.float64)
    return np.where(x64 >= 0.0, np.floor(x64 + 0.5), np.ceil(x64 - 0.5)).astype(np.float32)

def _c_trunc_div_i64(num: np.ndarray | int, den: int) -> np.ndarray | int:
    if isinstance(num, (int, np.integer)):
        n = int(num)
        return abs(n) // int(den) * (1 if n >= 0 else -1)
    arr = np.asarray(num, dtype=np.int64)
    return np.sign(arr) * (np.abs(arr) // int(den))

def _median_f32(arr_f32: np.ndarray) -> np.float32:
    n = int(arr_f32.size)
    if n == 0:
        return np.float32(0.0)
    s = np.sort(arr_f32.astype(np.float32), kind='mergesort')
    if n & 1:
        return np.float32(s[n // 2])
    return np.float32(np.float32(0.5) * np.float32(s[n // 2 - 1] + s[n // 2]))

def _rbj_coeffs_f32(kind: str, hz: float, q: float=0.70710678118) -> tuple[np.float32, ...]:
    hz_f = np.float32(hz)
    q_f = np.float32(q)
    w = np.float32(np.float32(2.0) * _PI_F32 * hz_f / _FS_F32)
    c = np.float32(math.cos(float(w)))
    s = np.float32(math.sin(float(w)))
    alpha = np.float32(s / np.float32(np.float32(2.0) * q_f))
    a0 = np.float32(np.float32(1.0) + alpha)
    a1 = np.float32(np.float32(-2.0) * c / a0)
    a2 = np.float32(np.float32(np.float32(1.0) - alpha) / a0)
    if kind == 'LP':
        one_m_c = np.float32(np.float32(1.0) - c)
        b0 = np.float32(one_m_c / np.float32(np.float32(2.0) * a0))
        b1 = np.float32(one_m_c / a0)
        b2 = b0
    elif kind == 'HP':
        one_p_c = np.float32(np.float32(1.0) + c)
        b0 = np.float32(one_p_c / np.float32(np.float32(2.0) * a0))
        b1 = np.float32(-np.float32(one_p_c / a0))
        b2 = b0
    elif kind == 'BP':
        b0 = np.float32(alpha / a0)
        b1 = np.float32(0.0)
        b2 = np.float32(-b0)
    else:
        raise ValueError(f'Unknown Biquad kind: {kind}')
    return (b0, b1, b2, a1, a2)

def _biquad_prime_vec(b0: np.ndarray, b1: np.ndarray, b2: np.ndarray, a1: np.ndarray, a2: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    num = np.float32(np.float32(b0 + b1) + b2)
    den = np.float32(np.float32(np.float32(1.0) + a1) + a2)
    y = np.float32(np.float32(num / den) * x0)
    z1 = np.float32(y - np.float32(b0 * x0))
    z2 = np.float32(np.float32(b2 * x0) - np.float32(a2 * y))
    return (z1, z2)
_S2_L1_SPECS = [('HP', 0.7, 0.70710678118), ('LP', 1.0, 0.70710678118), ('LP', 40.0, 0.70710678118), ('BP', 50.0, 12.5), ('HP', 1.0, 0.70710678118), ('HP', 1.0, 0.70710678118), ('HP', 30.0, 0.70710678118), ('HP', 5.0, 0.70710678118)]
_S2_L1 = tuple((np.array([c[k] for c in (_rbj_coeffs_f32(*sp) for sp in _S2_L1_SPECS)], dtype=np.float32) for k in range(5)))
_S2_L2_SPECS = [('LP', 40.0, 0.70710678118), ('LP', 100.0, 0.70710678118), ('LP', 100.0, 0.70710678118), ('LP', 15.0, 0.70710678118)]
_S2_L2 = tuple((np.array([c[k] for c in (_rbj_coeffs_f32(*sp) for sp in _S2_L2_SPECS)], dtype=np.float32) for k in range(5)))
_DETA_HP = _rbj_coeffs_f32('HP', 5.0, 0.70710678118)
_DETA_LP = _rbj_coeffs_f32('LP', 15.0, 0.70710678118)

def _valid_thresholds(cfg: dict) -> bool:

    def _fin(v: float) -> bool:
        return math.isfinite(float(v))
    return int(cfg['weak_p2p_min']) > 0 and int(cfg['p2p_max']) >= int(cfg['weak_p2p_min']) and (int(cfg['max_step']) > 0) and _fin(cfg['max_flat_ratio']) and (0.0 <= float(cfg['max_flat_ratio']) <= 1.0) and _fin(cfg['min_baseline_ratio']) and (0.0 <= float(cfg['min_baseline_ratio']) <= 1.0) and _fin(cfg['max_powerline_ratio']) and (0.0 < float(cfg['max_powerline_ratio']) <= 1.0) and _fin(cfg['max_hf_ratio']) and (0.0 < float(cfg['max_hf_ratio']) <= 1.0) and _fin(cfg['min_qrs_ratio']) and (0.0 <= float(cfg['min_qrs_ratio']) <= 1.0) and _fin(cfg['min_kurtosis']) and _fin(cfg['max_kurtosis']) and (float(cfg['min_kurtosis']) >= 0.0) and (float(cfg['max_kurtosis']) >= float(cfg['min_kurtosis'])) and _fin(cfg['min_bsqi']) and (0.0 <= float(cfg['min_bsqi']) <= 1.0) and _fin(cfg['min_qrs_correlation']) and (0.0 <= float(cfg['min_qrs_correlation']) <= 1.0) and _fin(cfg['min_block_variance_ratio']) and (0.0 <= float(cfg['min_block_variance_ratio']) <= 1.0)

def _empty_iir_result(samples: int=0, complete: bool=False, quality: str='weak-signal', stage: int=0) -> dict:
    return {'quality': quality, 'verdict': quality, 'reason_code': REASON_CODE_MAP.get(quality, 'UNKNOWN'), 'complete': bool(complete), 'stage': int(stage), 'p2p': 0, 'zero_crossings': 0, 'mean_abs': 0, 'samples': int(samples), 'flat_ratio': 0.0, 'max_step': 0, 'baseline_ratio': 0.0, 'powerline_ratio': 0.0, 'hf_ratio': 0.0, 'qrs_ratio': 0.0, 'kurtosis': 0.0, 'skewness': 0.0, 'bsqi': 0.0, 'median_correlation': 0.0, 'block_variance_ratio': 0.0, 'peaks_a': 0, 'peaks_b': 0, 'peak_overflow': False}

def _merge_iir_thresholds(thr: dict) -> dict:
    cfg = dict(IIR_V1_THRESHOLDS)
    alias = {'p2p_min': 'weak_p2p_min', 'zcr_max': 'zero_crossings_max'}
    for k, v in thr.items():
        if k in ('window',):
            continue
        target = alias.get(k, k)
        if target in cfg:
            cfg[target] = v
    return cfg

def _process_iir_v1(v_i32: np.ndarray, cfg: dict, full: bool) -> dict:
    n = int(v_i32.size)
    res = _empty_iir_result(samples=n, complete=True, quality='weak-signal', stage=0)
    if not _valid_thresholds(cfg):
        res['quality'] = res['verdict'] = 'invalid'
        res['reason_code'] = REASON_CODE_MAP['invalid']
        return res
    lo = int(v_i32.min())
    hi = int(v_i32.max())
    clipped = bool(np.any((v_i32 <= 0) | (v_i32 >= 4095)))
    sum_i64 = int(v_i32.astype(np.int64).sum())
    if n > 1:
        diffs = np.abs(v_i32[1:] - v_i32[:-1])
        flat = int(np.count_nonzero(diffs == 0))
        max_step = int(diffs.max())
        flat_ratio_f32 = np.float32(np.float32(flat) / np.float32(n - 1))
    else:
        flat = 0
        max_step = 0
        flat_ratio_f32 = np.float32(0.0)
    mean_f32 = np.float32(float(sum_i64) / float(n))
    p2p = int(hi - lo)
    x_f32 = v_i32.astype(np.float32) - mean_f32
    abs_sum = int(np.trunc(np.abs(x_f32)).astype(np.int64).sum())
    mean_abs = int(abs_sum // n)
    sign = (x_f32 > np.float32(0.0)).astype(np.int8) - (x_f32 < np.float32(0.0)).astype(np.int8)
    nz = sign[sign != 0]
    zc = int(np.count_nonzero(nz[1:] != nz[:-1])) if nz.size > 1 else 0
    res['p2p'] = p2p
    res['flat_ratio'] = float(flat_ratio_f32)
    res['max_step'] = max_step
    res['mean_abs'] = mean_abs
    res['zero_crossings'] = zc
    res['stage'] = 1
    if p2p < int(cfg['weak_p2p_min']) or flat_ratio_f32 > np.float32(cfg['max_flat_ratio']):
        q = 'weak-signal'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    if clipped:
        q = 'clipped'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    if p2p > int(cfg['p2p_max']) or max_step > int(cfg['max_step']):
        q = 'motion-artifact'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    b0_1, b1_1, b2_1, a1_1, a2_1 = _S2_L1
    b0_2, b1_2, b2_2, a1_2, a2_2 = _S2_L2
    first = np.full(8, x_f32[0], dtype=np.float32)
    z1_1, z2_1 = _biquad_prime_vec(b0_1, b1_1, b2_1, a1_1, a2_1, first)
    z1_2 = np.zeros(4, dtype=np.float32)
    z2_2 = np.zeros(4, dtype=np.float32)
    out_l1 = np.empty((n, 8), dtype=np.float32)
    out_l2 = np.empty((n, 4), dtype=np.float32)
    for i in range(n):
        xi = x_f32[i]
        y1 = b0_1 * xi + z1_1
        z1_1 = b1_1 * xi - a1_1 * y1 + z2_1
        z2_1 = b2_1 * xi - a2_1 * y1
        out_l1[i] = y1
        u2 = y1[4:8]
        y2 = b0_2 * u2 + z1_2
        z1_2 = b1_2 * u2 - a1_2 * y2 + z2_2
        z2_2 = b2_2 * u2 - a2_2 * y2
        out_l2[i] = y2
    warmup = 540 if full else 72
    y_hp = out_l1[:, 0]
    b_sig = out_l1[warmup:, 1].astype(np.float64)
    r_sig = out_l1[warmup:, 2].astype(np.float64)
    p_sig = out_l1[warmup:, 3].astype(np.float64)
    ref_sig = out_l2[warmup:, 0].astype(np.float64)
    br_sig = out_l2[warmup:, 1].astype(np.float64)
    h_sig = out_l2[warmup:, 2].astype(np.float64)
    q_sig = out_l2[warmup:, 3].astype(np.float64)
    ebase = float(np.inner(b_sig, b_sig))
    eraw = float(np.inner(r_sig, r_sig))
    eline = float(np.inner(p_sig, p_sig))
    eref = float(np.inner(ref_sig, ref_sig))
    ebroad = float(np.inner(br_sig, br_sig))
    ehf = float(np.inner(h_sig, h_sig))
    eqrs = float(np.inner(q_sig, q_sig))
    y_tail = y_hp[warmup:].astype(np.float64)
    mn_n = int(y_tail.size)
    if mn_n > 0:
        ym = float(y_tail.mean())
        yd = y_tail - ym
        yd2 = yd * yd
        m2 = float(yd2.sum())
        if m2 > 1e-09:
            m3 = float((yd2 * yd).sum())
            m4 = float((yd2 * yd2).sum())
            kurt_f32 = np.float32(float(mn_n) * m4 / (m2 * m2))
            skew_f32 = np.float32(math.sqrt(float(mn_n)) * m3 / (m2 * math.sqrt(m2)))
            res['kurtosis'] = float(kurt_f32)
            res['skewness'] = float(skew_f32)
    bas_raw = np.float32(1.0 - ebase / (eraw + 1e-09))
    bas_f32 = np.clip(bas_raw, np.float32(0.0), np.float32(1.0))
    pli_f32 = np.float32(eline / (eref + 1e-09))
    hf_f32 = np.float32(ehf / (ebroad + 1e-09))
    qrs_f32 = np.float32(eqrs / (eref + 1e-09))
    res['stage'] = 2
    res['baseline_ratio'] = float(bas_f32)
    res['powerline_ratio'] = float(pli_f32)
    res['hf_ratio'] = float(hf_f32)
    res['qrs_ratio'] = float(qrs_f32)
    if not (math.isfinite(float(hf_f32)) and math.isfinite(float(pli_f32)) and math.isfinite(float(bas_f32))):
        q = 'invalid'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    if pli_f32 > np.float32(cfg['max_powerline_ratio']):
        q = 'powerline'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    if hf_f32 > np.float32(cfg['max_hf_ratio']):
        q = 'emg-noise'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    thr_min_bas = np.float32(cfg['min_baseline_ratio'])
    if full and thr_min_bas > np.float32(0.0) and (bas_f32 < thr_min_bas):
        q = 'baseline-drift'
        res['quality'] = res['verdict'] = q
        res['reason_code'] = REASON_CODE_MAP[q]
        return res
    if not full:
        res['quality'] = res['verdict'] = 'ok'
        res['reason_code'] = 'OK'
        return res
    work_hp = np.clip(_c_roundf_arr(y_hp), np.float32(-32767.0), np.float32(32767.0)).astype(np.int16)
    abs_hp = np.abs(work_hp.astype(np.int32))
    blocks_10 = v_i32.reshape(10, 360).astype(np.float64)
    bm = blocks_10.mean(axis=1, keepdims=True)
    variances_f32 = ((blocks_10 - bm) ** 2).mean(axis=1).astype(np.float32)
    mid_var = _median_f32(variances_f32)
    bvr_f32 = np.float32(np.min(variances_f32) / np.float32(mid_var + np.float32(1e-09)))
    res['block_variance_ratio'] = float(bvr_f32)

    def _locate_peak(begin: int, end: int) -> int:
        if end >= ANALYSIS_SAMPLES:
            end = ANALYSIS_SAMPLES - 1
        seg = abs_hp[begin:end + 1]
        return int(begin + int(np.argmax(seg)))
    overflow = False

    def _add_peak(dest: list[int], p: int) -> None:
        nonlocal overflow
        if p < _HALF_QRS or p + _HALF_QRS >= ANALYSIS_SAMPLES:
            return
        if dest and p <= dest[-1]:
            return
        if dest and p - dest[-1] < 72:
            if int(abs_hp[p]) > int(abs_hp[dest[-1]]):
                dest[-1] = p
            return
        if len(dest) == MAX_PEAKS:
            overflow = True
            return
        dest.append(p)
    hp_f32 = work_hp.astype(np.float32)
    bh0, bh1, bh2, ah1, ah2 = _DETA_HP
    bl0, bl1, bl2, al1, al2 = _DETA_LP
    zh1_a, zh2_a = _biquad_prime_vec(np.array([bh0], dtype=np.float32), np.array([bh1], dtype=np.float32), np.array([bh2], dtype=np.float32), np.array([ah1], dtype=np.float32), np.array([ah2], dtype=np.float32), np.array([hp_f32[0]], dtype=np.float32))
    zh1, zh2 = (zh1_a[0], zh2_a[0])
    zl1, zl2 = (np.float32(0.0), np.float32(0.0))
    powers = np.empty(ANALYSIS_SAMPLES, dtype=np.float32)
    prev_y = np.float32(0.0)
    total_f64 = 0.0
    for i in range(ANALYSIS_SAMPLES):
        xi = hp_f32[i]
        yh = np.float32(np.float32(bh0 * xi) + zh1)
        zh1 = np.float32(np.float32(np.float32(bh1 * xi) - np.float32(ah1 * yh)) + zh2)
        zh2 = np.float32(np.float32(bh2 * xi) - np.float32(ah2 * yh))
        yl = np.float32(np.float32(bl0 * yh) + zl1)
        zl1 = np.float32(np.float32(np.float32(bl1 * yh) - np.float32(al1 * yl)) + zl2)
        zl2 = np.float32(np.float32(bl2 * yh) - np.float32(al2 * yl))
        d = np.float32(yl - prev_y)
        prev_y = yl
        total_f64 += float(d) * float(d)
        powers[i] = np.float32(d * d)
    thr_a = np.float32(np.float32(np.float32(total_f64 / float(ANALYSIS_SAMPLES)) * np.float32(0.65)) + np.float32(1e-06))
    mwi = np.zeros(54, dtype=np.float32)
    mwi_sum = np.float32(0.0)
    inv54 = np.float32(54.0)
    pa: list[int] = []
    onset = 0
    active = False
    for i in range(ANALYSIS_SAMPLES):
        pw = powers[i]
        slot = i % 54
        mwi_sum = np.float32(mwi_sum + np.float32(pw - mwi[slot]))
        mwi[slot] = pw
        high = bool(np.float32(mwi_sum / inv54) > thr_a)
        if high and (not active):
            onset = i
            active = True
        if active and (not high or i + 1 == ANALYSIS_SAMPLES):
            if i - onset >= 8:
                begin = onset - 54 if onset > 54 else 0
                _add_peak(pa, _locate_peak(begin, i))
            active = False
    grad = np.empty(ANALYSIS_SAMPLES, dtype=np.float32)
    grad[0] = np.float32(0.0)
    grad[1:] = np.abs(hp_f32[1:] - hp_f32[:-1])
    fast_ring = np.zeros(36, dtype=np.float32)
    slow_ring = np.zeros(216, dtype=np.float32)
    fast_sum = np.float32(0.0)
    slow_sum = np.float32(0.0)
    c36 = np.float32(36.0)
    c216 = np.float32(216.0)
    c1_4 = np.float32(1.4)
    c0_05 = np.float32(0.05)
    pb: list[int] = []
    onset = 0
    active = False
    for i in range(ANALYSIS_SAMPLES):
        di = grad[i]
        fi = i % 36
        si = i % 216
        fast_sum = np.float32(fast_sum + np.float32(di - fast_ring[fi]))
        fast_ring[fi] = di
        slow_sum = np.float32(slow_sum + np.float32(di - slow_ring[si]))
        slow_ring[si] = di
        lhs = np.float32(fast_sum / c36)
        rhs = np.float32(np.float32(np.float32(c1_4 * slow_sum) / c216) + c0_05)
        high = bool(lhs > rhs)
        if high and (not active):
            onset = i
            active = True
        if active and (not high or i + 1 == ANALYSIS_SAMPLES):
            if i - onset >= 8:
                begin = onset - 36 if onset > 36 else 0
                _add_peak(pb, _locate_peak(begin, i))
            active = False
    ka = len(pa)
    kb = len(pb)
    res['peaks_a'] = ka
    res['peaks_b'] = kb
    res['peak_overflow'] = bool(overflow)
    ia = 0
    ib = 0
    matched = 0
    while ia < ka and ib < kb:
        delta = pa[ia] - pb[ib]
        if delta < -43:
            ia += 1
        elif delta > 43:
            ib += 1
        else:
            matched += 1
            ia += 1
            ib += 1
    bsqi_f32 = np.float32(np.float32(2 * matched) / np.float32(ka + kb)) if ka + kb > 0 else np.float32(0.0)
    res['bsqi'] = float(bsqi_f32)
    med_corr_f32 = np.float32(0.0)
    if ka > 0:
        idx_mat = np.array(pa, dtype=np.int64)[:, None] + (np.arange(_TEMPLATE_LEN, dtype=np.int64) - _HALF_QRS)[None, :]
        beats_f32 = hp_f32[idx_mat]
        templ = np.empty(_TEMPLATE_LEN, dtype=np.float32)
        for col in range(_TEMPLATE_LEN):
            templ[col] = _median_f32(beats_f32[:, col])
        templ64 = templ.astype(np.float64)
        tm = float(templ64.mean())
        td = templ64 - tm
        tv = float(np.inner(td, td))
        beats64 = beats_f32.astype(np.float64)
        xm = beats64.mean(axis=1, keepdims=True)
        xd = beats64 - xm
        xv = (xd * xd).sum(axis=1)
        products = xd @ td
        corrs_f32 = (products / (np.sqrt(xv * tv) + 1e-09)).astype(np.float32)
        med_corr_f32 = np.clip(_median_f32(corrs_f32), np.float32(-1.0), np.float32(1.0))
        res['median_correlation'] = float(med_corr_f32)
    res['stage'] = 3
    kurt_check = np.float32(res['kurtosis'])
    if bool(cfg['enforce_morphology']) and (overflow or bsqi_f32 < np.float32(cfg['min_bsqi']) or med_corr_f32 < np.float32(cfg['min_qrs_correlation']) or (qrs_f32 < np.float32(cfg['min_qrs_ratio'])) or (kurt_check < np.float32(cfg['min_kurtosis'])) or (kurt_check > np.float32(cfg['max_kurtosis'])) or (bvr_f32 < np.float32(cfg['min_block_variance_ratio']))):
        q = 'morphology'
    else:
        q = 'ok'
    res['quality'] = res['verdict'] = q
    res['reason_code'] = REASON_CODE_MAP[q]
    return res

def evaluate_segment_iir_v1(samples_720, **thr) -> dict:
    if samples_720 is None:
        return _empty_iir_result(samples=0, complete=False)
    arr = np.asarray(samples_720).ravel()
    if arr.size < WINDOW_SAMPLES:
        return _empty_iir_result(samples=0, complete=False)
    v = arr[:WINDOW_SAMPLES].astype(np.int16).astype(np.int32)
    cfg = _merge_iir_thresholds(thr)
    return _process_iir_v1(v, cfg, full=False)

def evaluate_window_iir_v1(samples_3600, start: int=0, **thr) -> dict:
    if samples_3600 is None:
        return _empty_iir_result(samples=0, complete=False)
    arr = np.asarray(samples_3600).ravel()
    if arr.size != ANALYSIS_SAMPLES:
        return _empty_iir_result(samples=0, complete=False)
    ring_i16 = arr.astype(np.int16)
    s = int(start) % ANALYSIS_SAMPLES
    v = (np.roll(ring_i16, -s) if s != 0 else ring_i16).astype(np.int32)
    cfg = _merge_iir_thresholds(thr)
    return _process_iir_v1(v, cfg, full=True)

def _polyphase_resample_1d(x: np.ndarray, up: int, down: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return np.zeros(0, dtype=np.float64)
    g = math.gcd(int(up), int(down))
    up = int(up) // g
    down = int(down) // g
    if up == 1 and down == 1:
        return x.copy()
    key = (up, down)
    if key not in _POLY_CACHE:
        max_rate = max(up, down)
        f_c = 1.0 / float(max_rate)
        half_len = 10 * max_rate
        n_taps = 2 * half_len + 1
        t = np.arange(-half_len, half_len + 1, dtype=np.float64)
        h = f_c * np.sinc(f_c * t) * np.kaiser(n_taps, 5.0)
        h *= float(up) / float(h.sum())
        _POLY_CACHE[key] = (h, half_len)
    h, half_len = _POLY_CACHE[key]
    dc = float(x.mean())
    xz = x - dc
    n_out = int(math.ceil(x.size * up / float(down)))
    if up == 1:
        pad_left = half_len
        pad_right = max(half_len, (n_out - 1) * down + (h.size - half_len) - xz.size + 1)
        xp = np.pad(xz, (pad_left, pad_right), mode='constant', constant_values=0.0)
        h_rev = h[::-1]
        base_idx = np.arange(n_out, dtype=np.int64) * down
        y = np.zeros(n_out, dtype=np.float64)
        block = down
        for b0 in range(0, h_rev.size, block):
            b1 = min(b0 + block, h_rev.size)
            w_sub = h_rev[b0:b1]
            idx = base_idx[:, None] + np.arange(b0, b1, dtype=np.int64)[None, :]
            y += xp[idx] @ w_sub
        return y + dc
    up_sig = np.zeros(xz.size * up, dtype=np.float64)
    up_sig[::up] = xz
    conv = np.convolve(up_sig, h, mode='full')
    y = conv[half_len:half_len + n_out * down:down][:n_out]
    return y + dc

def ads1292r_mv_to_360_raw(x_mv, src_fs: int | float, gain_scale: float=1.0, uv_per_count: float=4.0, drop_on_clip: bool=False) -> np.ndarray:
    mv = np.asarray(x_mv, dtype=np.float64).ravel() * float(gain_scale)
    if mv.size == 0:
        return np.zeros(0, dtype=np.int16)
    mv = np.nan_to_num(mv, nan=0.0, posinf=20.0, neginf=-20.0)
    fs_in = int(round(float(src_fs)))
    if fs_in == ADS1292R_INPUT_HZ:
        mv_500 = mv
    elif fs_in > 0 and ADS1292R_INPUT_HZ // math.gcd(ADS1292R_INPUT_HZ, fs_in) <= 64:
        mv_500 = _polyphase_resample_1d(mv, ADS1292R_INPUT_HZ, fs_in)
    else:
        n_500 = max(1, int(round(mv.size * ADS1292R_INPUT_HZ / float(src_fs))))
        t_src = np.arange(mv.size, dtype=np.float64) / float(src_fs)
        t_dst = np.arange(n_500, dtype=np.float64) / float(ADS1292R_INPUT_HZ)
        mv_500 = np.interp(t_dst, t_src, mv)
    code_float = mv_500 * (1000.0 * 6.0 * 8388608.0 / 2420000.0)
    codes = np.clip(np.where(code_float >= 0.0, np.floor(code_float + 0.5), np.ceil(code_float - 0.5)), -8388608.0, 8388607.0).astype(np.int64)
    denom = int(round(6.0 * 8388608.0 * float(uv_per_count)))
    counts_500 = _c_trunc_div_i64(codes * 2420000, denom)
    clipped_500 = (codes >= ADS1292R_RAIL_LIMIT_CODE) | (codes <= -ADS1292R_RAIL_LIMIT_CODE) | (counts_500 <= -2048) | (counts_500 >= 2047)
    n500 = int(codes.size)
    if not drop_on_clip and (not bool(np.any(clipped_500))):
        if n500 == 1:
            interp_codes = codes[:1]
        else:
            m_max = (n500 - 1) * ADS1292R_OUTPUT_HZ // ADS1292R_INPUT_HZ
            if m_max <= 0:
                interp_codes = codes[:1]
            else:
                m = np.arange(1, m_max + 1, dtype=np.int64)
                target = m * ADS1292R_INPUT_HZ
                cur_idx = (target + ADS1292R_OUTPUT_HZ - 1) // ADS1292R_OUTPUT_HZ
                num = ADS1292R_OUTPUT_HZ + (target - cur_idx * ADS1292R_OUTPUT_HZ)
                prev_c = codes[cur_idx - 1]
                cur_c = codes[cur_idx]
                step_interp = prev_c + _c_trunc_div_i64((cur_c - prev_c) * num, ADS1292R_OUTPUT_HZ)
                interp_codes = np.empty(1 + m_max, dtype=np.int64)
                interp_codes[0] = codes[0]
                interp_codes[1:] = step_interp
        raw_counts = 2048 + _c_trunc_div_i64(interp_codes * 2420000, denom)
        return np.clip(raw_counts, 0, 4095).astype(np.int16)
    out_raw: list[int] = []
    remaining = 0
    have_prev = False
    prev_code = 0
    prev_clip = False
    phase = ADS1292R_INPUT_HZ
    for i in range(n500):
        c = int(codes[i])
        is_clip = bool(clipped_500[i])
        if drop_on_clip:
            if is_clip:
                remaining = SQI_RECOVERY_RAW_SAMPLES
                have_prev = False
                phase = ADS1292R_INPUT_HZ
                continue
            if remaining > 0:
                remaining -= 1
                if remaining > 0:
                    continue
            if not have_prev:
                prev_code = c
                have_prev = True
                val = 2048 + _c_trunc_div_i64(c * 2420000, denom)
                out_raw.append(max(0, min(4095, val)))
                continue
            phase -= ADS1292R_OUTPUT_HZ
            if phase <= 0:
                num = ADS1292R_OUTPUT_HZ + phase
                ic = prev_code + _c_trunc_div_i64((c - prev_code) * num, ADS1292R_OUTPUT_HZ)
                val = 2048 + _c_trunc_div_i64(ic * 2420000, denom)
                out_raw.append(max(0, min(4095, val)))
                phase += ADS1292R_INPUT_HZ
            prev_code = c
        else:
            if not have_prev:
                prev_code = c
                prev_clip = is_clip
                have_prev = True
                if is_clip:
                    out_raw.append(4095 if c >= 0 else 0)
                else:
                    val = 2048 + _c_trunc_div_i64(c * 2420000, denom)
                    out_raw.append(max(0, min(4095, val)))
                continue
            phase -= ADS1292R_OUTPUT_HZ
            if phase <= 0:
                num = ADS1292R_OUTPUT_HZ + phase
                if is_clip or prev_clip:
                    dom = c if is_clip else prev_code
                    out_raw.append(4095 if dom >= 0 else 0)
                else:
                    ic = prev_code + _c_trunc_div_i64((c - prev_code) * num, ADS1292R_OUTPUT_HZ)
                    val = 2048 + _c_trunc_div_i64(ic * 2420000, denom)
                    out_raw.append(max(0, min(4095, val)))
                phase += ADS1292R_INPUT_HZ
            prev_code = c
            prev_clip = is_clip
    return np.asarray(out_raw, dtype=np.int16)

def physical_gate(mv):
    """Reproduce the 500 Hz acquisition and 12-bit ADC mapping before APG."""
    if np.shape(mv)!=(3600,) or not np.isfinite(mv).all():
        raise ValueError("Expected 3600 finite millivolt samples")
    raw=ads1292r_mv_to_360_raw(mv,360)
    return all(evaluate_segment_iir_v1(x)["quality"]=="ok" for x in raw.reshape(5,720)) and evaluate_window_iir_v1(raw)["quality"]=="ok"

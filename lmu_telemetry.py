"""lmu_telemetry.py - read Le Mans Ultimate MoTeC logs (.ld/.ldx) and MoTeC track maps (.mt2)
without MoTeC i2 or CSV export. Verified 2026-09 against MoTeC i2 CSV exports (147/151 channels
bit-exact, the other 4 differ only by CSV display rounding).

Usage:
    from lmu_telemetry import read_ld, read_ldx, read_mt2, laps, lap_frame
    head, ch = read_ld(path)            # dict name -> {data, t, freq, unit}
    L = laps(ch)                        # [(lap_no, t_start, t_end), ...] from 'Lap Number'
    df = lap_frame(ch, t0, t1, fs=100)  # every channel resampled onto one time base + distance
"""
import struct, re, xml.etree.ElementTree as ET
import numpy as np

_CH = '<IIIIHHHHhhhh32s8s12s'   # prev, next, data_ptr, n, counter, dtype_a, dtype, freq, shift, mul, scale, dec, name, short, unit

def _s(b):
    return b.split(b'\0')[0].decode('latin1').strip()

def read_ld(path):
    """Return (header, channels). Scaling as LMU writes it:
       value = raw * mul * 10**-dec / scale + shift      (shift is NOT multiplied by mul)"""
    d = open(path, 'rb').read()
    meta = struct.unpack_from('<I', d, 8)[0]
    head = dict(date=_s(d[0x5E:0x6E]), time=_s(d[0x7E:0x8E]), driver=_s(d[0x9E:0xDE]),
                venue=_s(d[0x15E:0x19E]), vehicle_id=_s(d[0x1F54:0x1F94]), vehicle_desc=_s(d[0x1F94:0x1FD4]))
    ch, p = {}, meta
    while p:
        _, nxt, dptr, n, _, dta, dt, freq, shift, mul, scale, dec, name, short, unit = struct.unpack_from(_CH, d, p)
        fmt = {2: '<f2', 4: '<f4'}[dt] if dta == 0x07 else {1: '<i1', 2: '<i2', 4: '<i4'}[dt]
        raw = np.frombuffer(d, dtype=fmt, count=n, offset=dptr).astype(float)
        ch[_s(name)] = dict(data=raw * mul * 10.0 ** (-dec) / scale + shift, t=np.arange(n) / freq,
                            freq=freq, unit=_s(unit), short=_s(short))
        p = nxt
    return head, ch

def read_ldx(path):
    """MoTeC i2 sidecar (only exists once the log was opened in i2). Short/Long Comment, Fastest Time..."""
    out = {}
    for e in ET.parse(path).getroot().iter():
        if e.get('Id'):
            out[e.get('Id')] = e.get('Value')
    return out

def read_mt2(path):
    """MoTeC track map: markers {name: distance_m} and sections [(name, start_m, end_m)]."""
    d = open(path, 'rb').read()
    def u16(o):
        n = struct.unpack_from('<I', d, o)[0]
        return d[o + 4:o + 4 + n].decode('utf-16le').rstrip('\x00'), o + 4 + n
    markers = {}
    for m in re.finditer(rb'Marker\x02\x00\x00\x00\x04\x00\x00\x00Dist\x08\x00\x00\x00', d):
        o = m.end(); dist = struct.unpack_from('<d', d, o)[0]
        name, _ = u16(o + 8 + 8); markers[name] = dist
    sections = []
    for m in re.finditer(rb'Section\x03\x00\x00\x00\x07\x00\x00\x00Marker1', d):
        a, o = u16(m.end()); b, o = u16(o + 11); n, _ = u16(o + 8)
        sections.append((n, markers[a], markers[b]))
    return markers, sorted(sections, key=lambda s: s[1])

def laps(ch):
    """Lap boundaries from 'Lap Number' (50 Hz -> +-0.02 s). Returns [(lap_no, t0, t1)] incl. partial first/last."""
    L = ch['Lap Number']; t, v = L['t'], L['data']
    idx = np.nonzero(np.diff(v) != 0)[0] + 1
    edges = np.r_[0.0, t[idx], t[-1]]
    nums = np.r_[v[0], v[idx]]
    return [(int(n), float(a), float(b)) for n, a, b in zip(nums, edges[:-1], edges[1:])]

def lap_frame(ch, t0, t1, fs=100, venue_length=None):
    """All channels linearly resampled to fs Hz between t0 and t1, plus 'dist' (m, from Ground Speed,
    optionally scaled to the official lap length) and derived heave/roll/rake channels."""
    T = np.arange(t0, t1, 1.0 / fs)
    f = {k: np.interp(T, c['t'], c['data']) for k, c in ch.items()}
    f['t'] = T - t0
    d = np.cumsum(f['Ground Speed'] / 3.6 / fs)
    f['dist'] = d * (venue_length / d[-1]) if venue_length else d
    f['RHF'] = (f['Ride Height FL'] + f['Ride Height FR']) / 2
    f['RHR'] = (f['Ride Height RL'] + f['Ride Height RR']) / 2
    f['rake'] = f['RHR'] - f['RHF']
    f['heaveF'] = f['Front 3rd Pos']; f['heaveR'] = f['Rear 3rd Pos']        # == (L+R)/2 of Susp Pos
    f['rollF'] = (f['Susp Pos FL'] - f['Susp Pos FR']) / 2
    f['rollR'] = (f['Susp Pos RL'] - f['Susp Pos RR']) / 2
    return f

def section_of(dist, sections):
    for n, a, b in sections:
        if (a <= dist < b) or (a > b and (dist >= a or dist < b)):
            return n
    return '?'

def section_times(f, sections):
    """Time spent in each map section (handles the section that wraps over the S/F line)."""
    out = {}
    for n, a, b in sections:
        ta = np.interp(a, f['dist'], f['t']); tb = np.interp(b, f['dist'], f['t'])
        out[n] = tb - ta if a < b else (f['t'][-1] - ta) + tb
    return out

def heave_stop(x, tol=0.3, pct=99.8):
    """Heave-stop KPIs for a heave channel over a lap: limit (99.8th pct), mask of samples within tol."""
    lim = np.percentile(x, pct)
    return lim, x >= lim - tol

#!/usr/bin/env python3
"""
Astronomical models plotter for Sun and Moon.

Generates time-series plots of sky brightness, altitude, and apparent angular size
for a given location and date. Uses simplified ephemeris models and the Moon
Illusion model (Kaufman & Rock) for apparent size near the horizon.

Outputs: PNG chart (charts/) and/or CSV data (csv/) in separate folders.
Default: save chart, do not save CSV. Use --csv to save CSV, --no-chart to skip chart.
Requires kaleido for PNG export (pip install kaleido).

Usage:
    python altitude_plot.py --mode moon --date 2025-03-06
    python altitude_plot.py --mode sun --window sunrise --lat 51.11 --lon 17.04
"""
import argparse
import math
import sys
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Model parameters ──────────────────────────────────────────────────────────
SUN_BASE_DEG = 0.5332      # Apparent solar diameter at zenith (degrees)
MOON_BASE_DEG = 0.5182     # Apparent lunar diameter at zenith (degrees)
DEFAULT_C = 0.65           # Moon Illusion model coefficient (0–1)
DEFAULT_HD = 6.0           # Solar altitude (deg) defining "day" for sky brightness
DEFAULT_FREQ_MIN = 2       # Sampling interval in minutes

# Observational thresholds for rise/set (geometric altitude in degrees)
SUN_THRESH = -0.833        # Sun: atmospheric refraction correction
MOON_THRESH = 0.13         # Moon: parallax correction

# Default location: Wrocław (used when --lat/--lon not provided)
DEFAULT_LAT = 51.1079
DEFAULT_LON = 17.0385
DEFAULT_TZ = 'Europe/Warsaw'

# Moon phase emojis for full synodic cycle (~29.5 days)
MOON_PHASE_EMOJIS = [
    "🌑", "🌒", "🌒", "🌒", "🌒", "🌓", "🌓", "🌔", "🌔", "🌔", "🌔", 
    "🌕", "🌕", "🌕", "🌖", "🌖", "🌖", "🌖", "🌗", "🌗", "🌘", "🌘", 
    "🌘", "🌘", "🌑", "🌑", "🌑", "🌑"
]

# ── Sky view chart constants ───────────────────────────────────────────────────
SKY_HIGH_ALT = 15.0    # degrees above which illusion effect is negligible (window boundary)
SKY_VIEW_PRE_MIN = 30  # minutes before rise / after set to show in window
SKY_VIEW_DISC_STEP_MIN = 4  # draw a disc every N minutes (avoids comet-trail overlap)
SKY_HORIZON_CLEAR_DEG = 2.5  # disc centre must be this many degrees below y=0 to be fully hidden

# Sky background colour stops: (brightness_d, (R, G, B))
# d≈0.87 is the sky brightness at the exact rise/set threshold (sun alt ≈ -0.83°)
_SKY_STOPS = [
    (0.00, (  5,  10,  25)),   # #050A19
    (0.10, ( 10,  20,  40)),   # #0A1428
    (0.20, ( 20,  40,  90)),   # #14285A
    (0.35, ( 40,  80, 160)),   # #2850A0
    (0.50, ( 80, 110, 190)),   # #506EBE
    (0.87, (255, 150, 100)),   # #FF9664 – sunrise/sunset warm glow
    (1.00, ( 70, 130, 255)),   # #4682FF
]

# Body colours at horizon vs high altitude
_BODY_RGB = {
    'sun':  {'horizon': (255, 180,  80), 'high': (255, 244, 232)},
    'moon': {'horizon': (240, 200, 140), 'high': (235, 235, 225)},
}

def parse_args():
    """Parse and return command-line arguments."""
    p = argparse.ArgumentParser(description='Plot astronomical models for Sun/Moon.')
    p.add_argument('--mode', choices=['moon', 'sun'], default='moon',
                   help='Which body to emphasize in the plot')
    p.add_argument('--lat', type=float, default=None,
                   help='Latitude in degrees (default: %.4f, Wrocław)' % DEFAULT_LAT)
    p.add_argument('--lon', type=float, default=None,
                   help='Longitude in degrees (default: %.4f, Wrocław)' % DEFAULT_LON)
    p.add_argument('--tz', default=None,
                   help='Timezone (e.g. Europe/Warsaw); default: %s' % DEFAULT_TZ)
    p.add_argument('--date', default=None,
                   help='Date in ISO format (YYYY-MM-DD); defaults to today')
    p.add_argument('--window', choices=['full', 'moonrise', 'moonset', 'sunrise', 'sunset'],
                   default='full', help='Time window: full day or ±1h around an event')
    p.add_argument('--c', type=float, default=DEFAULT_C,
                   help='Moon Illusion coefficient (default: %s)' % DEFAULT_C)
    p.add_argument('--outdir', default='out_astro_models',
                   help='Base output directory; CSV and charts go to subdirs csv/ and charts/')
    p.add_argument('--no-chart', action='store_true',
                   help='Do not save chart (PNG); by default charts are saved')
    p.add_argument('--no-csv', action='store_true',
                   help='Do not save CSV (default: CSV is not saved; use --csv to enable)')
    p.add_argument('--csv', action='store_true',
                   help='Save CSV output (default: off)')
    p.add_argument('--sky-view', action='store_true',
                   help='Generate a visual sky-scene chart (requires --window sunrise/sunset/moonrise/moonset)')

    return p.parse_args()


def _location_label(lat, lon):
    """Format lat/lon as a short label for display (e.g. '51.11°N, 17.04°E')."""
    ns = 'N' if lat >= 0 else 'S'
    ew = 'E' if lon >= 0 else 'W'
    return f'{abs(lat):.2f}°{ns}, {abs(lon):.2f}°{ew}'


def _file_stem(lat, lon, target_date, mode, window):
    """Generate filename stem: date_latN/S_lonE/W_mode_window for easy traversal and sorting."""
    lat_str = f'{abs(lat):.2f}N' if lat >= 0 else f'{abs(lat):.2f}S'
    lon_str = f'{abs(lon):.2f}E' if lon >= 0 else f'{abs(lon):.2f}W'
    return f'{target_date}_{lat_str}_{lon_str}_{mode}_{window}'


def to_jd(dt):
    """Convert datetime to Julian Date (UTC)."""
    return 2451545.0 + (dt.timestamp() - 946728000.0) / 86400.0


def rad(deg):
    """Convert degrees to radians (normalized to 0–360)."""
    return math.radians(deg % 360)


def sun_ephemeris(jd):
    """Compute Sun RA, Dec, and ecliptic longitude (simplified model). Returns (ra_deg, dec_deg, lam_deg)."""
    T = (jd - 2451545.0) / 36525.0
    L0 = 280.46646 + 36000.76983 * T
    M = 357.52911 + 35999.05029 * T
    C = (1.914602 - 0.004817*T) * math.sin(rad(M)) + 0.019993 * math.sin(rad(2*M))
    lam = L0 + C
    eps = 23.439291 - 0.0130042 * T
    ra = math.atan2(math.cos(rad(eps)) * math.sin(rad(lam)), math.cos(rad(lam)))
    dec = math.asin(math.sin(rad(eps)) * math.sin(rad(lam)))
    return math.degrees(ra) % 360.0, math.degrees(dec), lam % 360.0


def moon_ephemeris(jd):
    """Compute Moon RA, Dec, and ecliptic longitude (simplified model). Returns (ra_deg, dec_deg, lam_deg)."""
    T = (jd - 2451545.0) / 36525.0
    Lp = 218.3164477 + 481267.88123421 * T
    D = 297.8501921 + 445267.1114034 * T
    M = 357.5291092 + 35999.0502909 * T
    Mp = 134.9633964 + 477198.8675055 * T
    F = 93.2720950 + 483202.0175233 * T
    D_r = rad(D); M_r = rad(M); Mp_r = rad(Mp); F_r = rad(F)

    l_terms = (6288774 * math.sin(Mp_r) + 1274027 * math.sin(Mp_r - 2*D_r) + 658314 * math.sin(2*D_r) + 213618 * math.sin(2*Mp_r) - 185116 * math.sin(M_r) - 114332 * math.sin(2*F_r) + 58793 * math.sin(2*Mp_r - 2*D_r) + 57066 * math.sin(Mp_r + M_r - 2*D_r) + 53322 * math.sin(Mp_r + 2*D_r) + 45758 * math.sin(Mp_r - M_r)) / 1000000.0
    lam = (Lp + l_terms) % 360.0

    b_terms = (5128122 * math.sin(F_r) + 280602 * math.sin(Mp_r + F_r) + 277693 * math.sin(Mp_r - F_r) + 173237 * math.sin(F_r - 2*D_r) + 55413 * math.sin(Mp_r + F_r - 2*D_r) + 46271 * math.sin(F_r + 2*D_r) + 32573 * math.sin(Mp_r - F_r - 2*D_r) + 17198 * math.sin(2*Mp_r + F_r) + 9266 * math.sin(M_r + F_r) + 8822 * math.sin(2*Mp_r - F_r)) / 1000000.0
    bet = b_terms

    eps = 23.439291 - 0.0130042 * T
    lam_r = rad(lam); bet_r = math.radians(bet); eps_r = math.radians(eps)
    ra = math.atan2(math.sin(lam_r) * math.cos(eps_r) - math.tan(bet_r) * math.sin(eps_r), math.cos(lam_r))
    dec = math.asin(math.sin(bet_r) * math.cos(eps_r) + math.cos(bet_r) * math.sin(eps_r) * math.sin(lam_r))

    return math.degrees(ra) % 360.0, math.degrees(dec), lam % 360.0


def moon_phase_info(jd):
    """Return (illumination_fraction_percent, phase_emoji) for the given Julian Date."""
    _, _, sun_lam = sun_ephemeris(jd)
    _, _, moon_lam = moon_ephemeris(jd)
    D = (moon_lam - sun_lam) % 360.0
    fraction = (1 - math.cos(math.radians(D))) / 2.0
    phase_index = int((D / 360.0) * 28) % 28
    return fraction * 100.0, MOON_PHASE_EMOJIS[phase_index]


def gmst_hours(jd):
    """Greenwich Mean Sidereal Time in hours (0–24)."""
    T = (jd - 2451545.0) / 36525.0
    theta = 280.46061837 + 360.98564736629 * (jd - 2451545.0) + 0.000387933 * T**2 - T**3 / 38710000.0
    return (theta % 360.0) / 15.0


def geo_altitude(ra_deg, dec_deg, gmst_h, lat_deg, lon_deg):
    """Geometric altitude (degrees) of a body at given RA/Dec and observer location."""
    lst_h = (gmst_h + lon_deg / 15.0) % 24.0
    H = math.radians(15.0 * (lst_h - ra_deg / 15.0))
    lat = math.radians(lat_deg)
    dec = math.radians(dec_deg)
    sh = math.sin(lat)*math.sin(dec) + math.cos(lat)*math.cos(dec)*math.cos(H)
    return math.degrees(math.asin(max(-1.0, min(1.0, sh))))


def geo_azimuth(ra_deg, dec_deg, gmst_h, lat_deg, lon_deg):
    """Azimuth (degrees, 0=N, 90=E, 180=S, 270=W) of a body at given RA/Dec and observer location."""
    lst_h = (gmst_h + lon_deg / 15.0) % 24.0
    H = math.radians(15.0 * (lst_h - ra_deg / 15.0))
    lat = math.radians(lat_deg)
    dec = math.radians(dec_deg)
    sin_alt = math.sin(lat)*math.sin(dec) + math.cos(lat)*math.cos(dec)*math.cos(H)
    cos_alt = math.sqrt(max(0.0, 1.0 - sin_alt*sin_alt))
    if cos_alt < 1e-10:
        cos_alt = 1e-10
    sin_az = math.cos(dec) * math.sin(H) / cos_alt
    cos_az = (math.sin(dec) - sin_alt * math.sin(lat)) / (cos_alt * math.cos(lat))
    return (math.degrees(math.atan2(sin_az, cos_az)) + 360.0) % 360.0

def sky_brightness(sun_alt_deg, h_day=DEFAULT_HD):
    """Sky brightness 0–1 from solar altitude; 0 at nautical twilight (-18°), 1 at day."""
    h = np.asarray(sun_alt_deg, float)
    s = 1.0 / (1.0 + np.exp(-0.35 * (h + 6.0)))
    sn = 1.0 / (1.0 + np.exp(-0.35 * (-18.0 + 6.0)))
    sd = 1.0 / (1.0 + np.exp(-0.35 * (h_day + 6.0)))
    out = np.where(h <= -18.0, 0.0, np.where(h >= h_day, 1.0, (s - sn) / (sd - sn)))
    return np.clip(out, 0.0, 1.0)

def illusion_multiplier(alt_deg, c=DEFAULT_C):
    """Kaufman & Rock Moon Illusion multiplier: apparent size increase near horizon."""
    h = np.asarray(alt_deg, float)
    return 1.0 + (0.03 + 0.77 * c) * np.exp(-np.clip(h, 0.0, None) / 10.0)

def apparent_size_deg(base_deg, alt_deg, c=DEFAULT_C):
    """Apparent angular diameter (degrees); NaN when body is below horizon."""
    h = np.asarray(alt_deg, float)
    return np.where(h >= 0.0, base_deg * illusion_multiplier(h, c), np.nan)

def find_crossings(times, values, thresh):
    """Find times when values cross threshold upward (ups) and downward (downs)."""
    y = np.asarray(values) - thresh
    ups, downs = [], []
    for i in range(len(y) - 1):
        y0, y1 = y[i], y[i+1]
        if y1 == y0: continue
        if y0 < 0 <= y1:
            frac = -y0 / (y1 - y0)
            ups.append(times[i] + (times[i+1] - times[i]) * frac)
        elif y0 > 0 >= y1:
            frac = -y0 / (y1 - y0)
            downs.append(times[i] + (times[i+1] - times[i]) * frac)
    return ups, downs

def get_event_for_day(events, target_date, tz):
    """Return the first event in events that falls on target_date (local time), or None."""
    for ev in events:
        if ev.astimezone(tz).date() == target_date:
            return ev
    return None


def azimuth_at_event(ev_dt, lat, lon, body='sun'):
    """Return azimuth (degrees) at given event time for sun or moon. Returns None if ev_dt is None."""
    if ev_dt is None:
        return None
    dt_u = ev_dt.astimezone(ZoneInfo('UTC'))
    jd = to_jd(dt_u)
    gmst = gmst_hours(jd)
    if body == 'sun':
        ra, dec, _ = sun_ephemeris(jd)
    else:
        ra, dec, _ = moon_ephemeris(jd)
    return geo_azimuth(ra, dec, gmst, lat, lon)


def _azimuth_label(az_deg):
    """Format azimuth as e.g. '92°' or '268°'."""
    if az_deg is None:
        return '—'
    return f'{az_deg:.0f}°'


# ── Sky view colour helpers ───────────────────────────────────────────────────

def _interp_rgb(c0, c1, t):
    """Linearly interpolate two (R,G,B) tuples by factor t in [0,1]."""
    return tuple(int(a + t * (b - a)) for a, b in zip(c0, c1))


def _rgb_hex(rgb):
    return '#{:02x}{:02x}{:02x}'.format(*rgb)


def _sky_color(d):
    """Sky background hex colour for brightness value d in [0,1]."""
    d = max(0.0, min(1.0, float(d)))
    for i in range(len(_SKY_STOPS) - 1):
        d0, c0 = _SKY_STOPS[i]
        d1, c1 = _SKY_STOPS[i + 1]
        if d <= d1:
            t = (d - d0) / (d1 - d0)
            return _rgb_hex(_interp_rgb(c0, c1, t))
    return _rgb_hex(_SKY_STOPS[-1][1])


def _body_color_rgba(alt_deg, body='sun'):
    """
    RGBA colour string for the body disc.
    Colour transitions from horizon to high based on altitude.
    Opacity fades for altitudes below zero (body setting behind horizon).
    """
    t = max(0.0, min(1.0, alt_deg / SKY_HIGH_ALT))
    c = _BODY_RGB[body]
    r, g, b = _interp_rgb(c['horizon'], c['high'], t)
    alpha = max(0.0, min(1.0, 1.0 + alt_deg / 4.0)) if alt_deg < 0.0 else 1.0
    return f'rgba({r},{g},{b},{alpha:.3f})'


def create_sky_view(times_48h, sun_alt_48h, moon_alt_48h, events_today,
                    args, lat, lon, tz, target_date, moon_frac, moon_emoji):
    """
    Generate a visual sky-scene chart showing the Sun or Moon rising/setting:
    - Background: gradient strips coloured by sky brightness
    - Body: coloured disc at each time step, size proportional to apparent angular diameter
    - Window: from SKY_VIEW_PRE_MIN before event to altitude SKY_HIGH_ALT (or vice versa)
    Returns a Plotly Figure or None if the event is unavailable.
    """
    window = args.window
    if window == 'full':
        print('Warning: --sky-view requires --window sunrise/sunset/moonrise/moonset', file=sys.stderr)
        return None

    is_rise     = window.endswith('rise')
    is_sun_body = window.startswith('sun')
    body_name   = 'sun' if is_sun_body else 'moon'
    base_deg    = SUN_BASE_DEG if is_sun_body else MOON_BASE_DEG
    body_alt_48h = sun_alt_48h if is_sun_body else moon_alt_48h

    center_ev = events_today.get(window)
    if center_ev is None:
        print(f'Warning: no {window} event found for {target_date}', file=sys.stderr)
        return None

    # Search ±3 h around event to locate HIGH_ALT crossing
    s_start = center_ev - timedelta(hours=3)
    s_end   = center_ev + timedelta(hours=3)
    s_mask  = [(s_start <= t <= s_end) for t in times_48h]
    times_s      = [t for t, m in zip(times_48h,     s_mask) if m]
    body_alts_s  = [a for a, m in zip(body_alt_48h,  s_mask) if m]
    sun_alts_s   = [a for a, m in zip(sun_alt_48h,   s_mask) if m]

    # Determine display window
    if is_rise:
        win_start = center_ev - timedelta(minutes=SKY_VIEW_PRE_MIN)
        win_end   = times_s[-1]
        for t, a in zip(times_s, body_alts_s):
            if t > center_ev and a >= SKY_HIGH_ALT:
                win_end = t
                break
    else:
        win_end   = center_ev + timedelta(minutes=SKY_VIEW_PRE_MIN)
        win_start = times_s[0]
        for t, a in zip(reversed(times_s), reversed(body_alts_s)):
            if t < center_ev and a >= SKY_HIGH_ALT:
                win_start = t
                break

    w_mask      = [(win_start <= t <= win_end) for t in times_s]
    times_w     = [t for t, m in zip(times_s,    w_mask) if m]
    body_alts_w = np.array([a for a, m in zip(body_alts_s, w_mask) if m])
    sun_alts_w  = np.array([a for a, m in zip(sun_alts_s,  w_mask) if m])

    if len(times_w) < 2:
        return None

    sky_b_w = sky_brightness(sun_alts_w, DEFAULT_HD)
    # Use max(alt, 0) so disc keeps its horizon-size even when slightly below horizon
    app_sizes = base_deg * illusion_multiplier(np.maximum(body_alts_w, 0.0), args.c)

    x_vals = [t.astimezone(tz).replace(tzinfo=None) for t in times_w]
    x_step = x_vals[1] - x_vals[0]
    y_min  = max(-8.0, float(body_alts_w.min()) - 2.0)
    y_max  = float(body_alts_w.max()) + 4.0

    fig = go.Figure()

    # ── Background gradient strips ────────────────────────────────────────────
    for i in range(len(x_vals)):
        x0 = x_vals[i]
        x1 = x_vals[i + 1] if i + 1 < len(x_vals) else x_vals[i] + x_step
        fig.add_shape(
            type='rect', xref='x', yref='y',
            x0=x0, x1=x1, y0=y_min, y1=y_max,
            fillcolor=_sky_color(float(sky_b_w[i])),
            line_width=0, layer='below',
        )

    # Ground below horizon (semi-opaque dark overlay)
    fig.add_shape(
        type='rect', xref='x', yref='y',
        x0=x_vals[0], x1=x_vals[-1] + x_step, y0=y_min, y1=0.0,
        fillcolor='rgba(10,6,3,0.90)', line_width=0, layer='above',
    )

    # Horizon reference line
    fig.add_shape(
        type='line', xref='x', yref='y',
        x0=x_vals[0], x1=x_vals[-1] + x_step, y0=0, y1=0,
        line=dict(color='rgba(210,210,180,0.55)', width=1.2, dash='dot'),
    )

    # ── Body disc traces ──────────────────────────────────────────────────────
    BASE_PX = 38.0
    scale   = BASE_PX / base_deg  # scale factor: degrees → pixels

    body_colors = [_body_color_rgba(float(a), body_name) for a in body_alts_w]
    mk_sizes    = [float(s) * scale for s in app_sizes]

    # Subsample disc positions so circles never visually overlap.
    # Compute step dynamically: target spacing = 2.5 × max disc diameter.
    chart_plot_px = 1090.0  # approximate plot-area width in pixels
    total_min = (x_vals[-1] - x_vals[0]).total_seconds() / 60.0
    px_per_min = chart_plot_px / max(total_min, 1.0)
    max_disc_px = BASE_PX * (1.0 + (0.03 + 0.77 * args.c))  # disc size at horizon
    min_spacing_px = max_disc_px * 1.2
    dyn_step_min = min_spacing_px / px_per_min
    disc_step = max(1, round(max(SKY_VIEW_DISC_STEP_MIN, dyn_step_min) / DEFAULT_FREQ_MIN))
    disc_idx  = list(range(0, len(x_vals), disc_step))

    # Snap the extreme below-horizon disc so the entire circle sits under y=0.
    # For rise: snap the last below-horizon disc; for set: the first.
    below_pairs = [(j, i) for j, i in enumerate(disc_idx) if body_alts_w[i] < 0]
    if below_pairs:
        if is_rise:
            j_ext, i_ext = below_pairs[-1]   # last below-horizon disc (closest to event)
            if body_alts_w[i_ext] > -SKY_HORIZON_CLEAR_DEG:
                cands = [i for i in range(i_ext + 1) if body_alts_w[i] <= -SKY_HORIZON_CLEAR_DEG]
                if cands:
                    disc_idx[j_ext] = max(cands)  # nearest qualifying index before event
        else:
            j_ext, i_ext = below_pairs[0]    # first below-horizon disc (closest to event)
            if body_alts_w[i_ext] > -SKY_HORIZON_CLEAR_DEG:
                cands = [i for i in range(i_ext, len(body_alts_w)) if body_alts_w[i] <= -SKY_HORIZON_CLEAR_DEG]
                if cands:
                    disc_idx[j_ext] = min(cands)  # nearest qualifying index after event

    x_disc    = [x_vals[i]         for i in disc_idx]
    y_disc    = [body_alts_w[i]    for i in disc_idx]
    col_disc  = [body_colors[i]    for i in disc_idx]
    sz_disc   = [mk_sizes[i]       for i in disc_idx]

    # Glow (single layer, modest size – applied to subsampled positions)
    fig.add_trace(go.Scatter(
        x=x_disc, y=y_disc,
        mode='markers',
        marker=dict(
            size=[s * 1.3 for s in sz_disc],
            color=col_disc,
            opacity=0.20,
            line_width=0,
        ),
        hoverinfo='skip', showlegend=False,
    ))
    # Main disc with thin dark border for visual separation
    fig.add_trace(go.Scatter(
        x=x_disc, y=y_disc,
        mode='markers',
        marker=dict(
            size=sz_disc,
            color=col_disc,
            line=dict(width=1.5, color='rgba(0,0,0,0.55)'),
        ),
        hovertemplate='%{x|%H:%M}<br>alt: %{y:.1f}°<extra></extra>',
        showlegend=False,
        name=body_name,
    ))

    # ── Event marker (exact rise/set line) ───────────────────────────────────
    ev_plot  = center_ev.astimezone(tz).replace(tzinfo=None)
    ev_color = '#ffb000' if is_sun_body else '#b0c7ff'
    fig.add_vline(x=ev_plot, line_color=ev_color, line_width=1.5, line_dash='dash', opacity=0.65)

    # ── Layout ────────────────────────────────────────────────────────────────
    tick_x = [x for x in x_vals if x.minute % 5 == 0]
    x_range = [x_vals[0], x_vals[-1] + x_step]

    loc_label  = _location_label(lat, lon)
    title_date = target_date.strftime('%d.%m.%Y')
    ev_time    = center_ev.astimezone(tz).strftime('%H:%M')
    az         = azimuth_at_event(center_ev, lat, lon, body_name)
    az_str     = _azimuth_label(az)
    icon       = '☀' if is_sun_body else moon_emoji
    body_label = 'SUN' if is_sun_body else f'MOON ({moon_frac:.0f}% ill.)'
    ev_label   = window.replace('rise', ' rise').replace('set', ' set').upper()

    fig.update_layout(
        title=dict(
            text=(
                f'{icon} <b>{body_label}</b> {ev_label} – {loc_label}, {title_date}'
                f'<br><span style="font-size:12px;font-weight:normal;color:#bfbfbf">'
                f'{ev_time} local (az {az_str})'
                f'</span>'
            ),
            font_size=16,
        ),
        xaxis=dict(
            range=x_range, tickvals=tick_x, tickformat='%H:%M',
            tickfont_size=11, title_text='Local time', title_font_size=12,
            gridcolor='rgba(255,255,255,0.07)', zeroline=False,
            linecolor='rgba(200,200,200,0.25)',
        ),
        yaxis=dict(
            range=[y_min, y_max],
            title_text='Altitude [°]', title_font_size=12, tickfont_size=11,
            gridcolor='rgba(255,255,255,0.07)', zeroline=False,
            linecolor='rgba(200,200,200,0.25)',
        ),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(8,12,24,1)',
        font=dict(color='#d8d8d8'),
        margin=dict(l=70, r=40, t=110, b=60),
        height=580, width=1200,
        showlegend=False,
        hovermode='x unified',
    )

    return fig


def main():
    """Run the astronomical models plotter."""
    args = parse_args()
    lat = args.lat if args.lat is not None else DEFAULT_LAT
    lon = args.lon if args.lon is not None else DEFAULT_LON
    tz_name = args.tz or DEFAULT_TZ

    if not (-90 <= lat <= 90):
        print(f"Error: latitude must be -90 to 90, got {lat}", file=sys.stderr)
        sys.exit(1)
    if not (-180 <= lon <= 180):
        print(f"Error: longitude must be -180 to 180, got {lon}", file=sys.stderr)
        sys.exit(1)

    loc_label = _location_label(lat, lon)
    tz = ZoneInfo(tz_name)
    target_date = date.fromisoformat(args.date) if args.date else datetime.now(tz).date()

    start_dt = datetime.combine(target_date, time(0,0), tzinfo=tz) - timedelta(hours=12)
    end_dt = datetime.combine(target_date, time(0,0), tzinfo=tz) + timedelta(hours=36)

    times_48h = []
    t = start_dt
    while t <= end_dt:
        times_48h.append(t)
        t += timedelta(minutes=DEFAULT_FREQ_MIN)

    sun_alt_48h, moon_alt_48h = [], []
    for dt in times_48h:
        dt_u = dt.astimezone(ZoneInfo('UTC'))
        jd = to_jd(dt_u)
        gmst = gmst_hours(jd)

        ra_s, dec_s, _ = sun_ephemeris(jd)
        sun_alt_48h.append(geo_altitude(ra_s, dec_s, gmst, lat, lon))

        ra_m, dec_m, _ = moon_ephemeris(jd)
        moon_alt_48h.append(geo_altitude(ra_m, dec_m, gmst, lat, lon))

    sun_rises, sun_sets = find_crossings(times_48h, sun_alt_48h, SUN_THRESH)
    moon_rises, moon_sets = find_crossings(times_48h, moon_alt_48h, MOON_THRESH)

    events_today = {
        'sunrise': get_event_for_day(sun_rises, target_date, tz),
        'sunset': get_event_for_day(sun_sets, target_date, tz),
        'moonrise': get_event_for_day(moon_rises, target_date, tz),
        'moonset': get_event_for_day(moon_sets, target_date, tz),
    }

    noon_dt = datetime.combine(target_date, time(12,0), tzinfo=tz).astimezone(ZoneInfo('UTC'))
    moon_frac, moon_emoji = moon_phase_info(to_jd(noon_dt))

    day_start = datetime.combine(target_date, time(0,0), tzinfo=tz)
    day_end = day_start + timedelta(days=1)

    center_ev = None
    if args.window != 'full':
        center_ev = events_today.get(args.window)
        if center_ev is None:
            if args.window == 'moonrise' and moon_rises:
                center_ev = moon_rises[1] if len(moon_rises) > 1 else moon_rises[0]
            elif args.window == 'moonset' and moon_sets:
                center_ev = moon_sets[1] if len(moon_sets) > 1 else moon_sets[0]
            elif args.window == 'sunrise' and sun_rises:
                center_ev = sun_rises[1] if len(sun_rises) > 1 else sun_rises[0]
            elif args.window == 'sunset' and sun_sets:
                center_ev = sun_sets[1] if len(sun_sets) > 1 else sun_sets[0]
        if center_ev:
            day_start = center_ev - timedelta(hours=1)
            day_end = center_ev + timedelta(hours=1)

    mask = [(day_start <= t <= day_end) for t in times_48h]
    times = [t for t, m in zip(times_48h, mask) if m]
    sun_alt = np.array(sun_alt_48h)[mask]
    moon_alt = np.array(moon_alt_48h)[mask]

    sky_b = sky_brightness(sun_alt, DEFAULT_HD)
    sun_app = apparent_size_deg(SUN_BASE_DEG, sun_alt, args.c)
    moon_app = apparent_size_deg(MOON_BASE_DEG, moon_alt, args.c)

    df = pd.DataFrame({
        'time_local': times,
        'sun_alt_deg': sun_alt,
        'moon_alt_deg': moon_alt,
        'sky_brightness': sky_b,
        'sun_app_deg': sun_app,
        'moon_app_deg': moon_app,
    })

    # Use timezone-naive datetimes for Plotly compatibility
    x_vals = [t.astimezone(tz).replace(tzinfo=None) for t in times]

    if args.mode == 'sun':
        rows = [
            ('Sky brightness', sky_b, '0–1', '#f5c518', 'rgba(245,197,24,0.24)'),
            ('Sun altitude', sun_alt, 'degrees [°]', '#ff7f0e', 'rgba(255,127,14,0.18)'),
            ('Sun apparent size', sun_app, 'degrees [°]', '#d45000', 'rgba(212,80,0,0.18)'),
        ]
        icon = '☀'
    else:
        rows = [
            ('Sky brightness', sky_b, '0–1', '#f5c518', 'rgba(245,197,24,0.24)'),
            ('Moon altitude', moon_alt, 'degrees [°]', '#6490f5', 'rgba(100,144,245,0.18)'),
            ('Moon apparent size', moon_app, 'degrees [°]', '#9b69d4', 'rgba(155,105,212,0.18)'),
        ]
        icon = '🌙'

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.10,
        subplot_titles=[r[0] for r in rows], row_heights=[0.28, 0.36, 0.36]
    )

    for i, (name, y, ylab, linec, fillc) in enumerate(rows, start=1):
        fig.add_trace(go.Scatter(
            x=x_vals, y=y, mode='lines', name=name,
            line=dict(color=linec, width=2.5), fill='tozeroy', fillcolor=fillc,
            hovertemplate='%{x|%H:%M}<br>%{y:.4f}<extra></extra>'
        ), row=i, col=1)
        fig.update_yaxes(title_text=ylab, title_font_size=11, tickfont_size=10, row=i, col=1)

    fig.add_hline(y=0, line_dash='dot', line_color='#888', opacity=0.8, row=2, col=1)
    fig.add_hline(y=0, line_dash='dot', line_color='#888', opacity=0.8, row=3, col=1)

    marker_info = {
        'sunrise': ('#ffb000', '↑☀ rise'),
        'sunset': ('#ff6a00', '↓☀ set'),
        'moonrise': ('#b0c7ff', '↑🌙 rise'),
        'moonset': ('#8f9ad6', '↓🌙 set'),
    }

    all_events = {'sunrise': sun_rises, 'sunset': sun_sets, 'moonrise': moon_rises, 'moonset': moon_sets}
    for ev_name, ev_list in all_events.items():
        color, label = marker_info[ev_name]
        for ev in ev_list:
            if day_start <= ev <= day_end:
                ev_plot = ev.astimezone(tz).replace(tzinfo=None)

                for r in (1, 2, 3):
                    fig.add_vline(x=ev_plot, line_color=color, line_width=1.5, line_dash='dash', opacity=0.8, row=r, col=1)
                fig.add_annotation(
                    x=ev_plot, y=1.0, yref='paper', text=label, showarrow=False,
                    xanchor='left', font=dict(size=10, color=color),
                    bgcolor='rgba(0,0,0,0.4)', bordercolor=color, borderwidth=1
                )

    if args.window == 'full':
        tick_x = [t.astimezone(tz).replace(tzinfo=None) for t in times if t.minute == 0 and t.hour % 2 == 0]
    else:
        tick_x = [t.astimezone(tz).replace(tzinfo=None) for t in times if t.minute % 15 == 0]

    for r in (1, 2, 3):
        fig.update_xaxes(tickvals=tick_x, tickformat='%H:%M', tickfont_size=10, row=r, col=1)
    fig.update_xaxes(title_text='Local time', title_font_size=11, row=3, col=1)

    for ann in fig.layout.annotations:
        ann.font.size = 12

    def fmt(ev): return '—' if ev is None else ev.astimezone(tz).strftime('%H:%M')
    sun_rise_az = azimuth_at_event(events_today['sunrise'], lat, lon, 'sun')
    sun_set_az = azimuth_at_event(events_today['sunset'], lat, lon, 'sun')
    moon_rise_az = azimuth_at_event(events_today['moonrise'], lat, lon, 'moon')
    moon_set_az = azimuth_at_event(events_today['moonset'], lat, lon, 'moon')
    line1 = f'☀ rise: {fmt(events_today["sunrise"])} (az {_azimuth_label(sun_rise_az)})   ☀ set: {fmt(events_today["sunset"])} (az {_azimuth_label(sun_set_az)})'
    line2 = f'{moon_emoji} rise: {fmt(events_today["moonrise"])} (az {_azimuth_label(moon_rise_az)})   {moon_emoji} set: {fmt(events_today["moonset"])} (az {_azimuth_label(moon_set_az)})   (illumination: {moon_frac:.0f}%)'

    title_date = target_date.strftime("%d.%m.%Y")
    fig.update_layout(
        title=dict(
            text=(
                f'{icon} <b>{args.mode.upper()}</b> – {loc_label}, {title_date}'
                f'<br><span style="font-size:13px;font-weight:normal;color:#bfbfbf">{line1}</span>'
                f'<br><span style="font-size:13px;font-weight:normal;color:#bfbfbf">{line2}</span>'
            ),
            font_size=17,
        ),
        showlegend=False, hovermode='x unified',
        margin=dict(l=70, r=40, t=135, b=60),
        height=860, width=1100,
        plot_bgcolor='rgba(20,20,30,0.95)', paper_bgcolor='rgba(20,20,30,1)',
        font=dict(color='#d8d8d8')
    )
    fig.update_xaxes(gridcolor='rgba(100,100,100,0.3)', zeroline=False)
    fig.update_yaxes(gridcolor='rgba(100,100,100,0.3)', zeroline=False)

    save_csv = args.csv and not args.no_csv
    save_chart = not args.no_chart

    outputs = []
    if save_csv:
        base_dir = Path(args.outdir)
        csv_dir = base_dir / 'csv'
        csv_dir.mkdir(parents=True, exist_ok=True)
        stem = _file_stem(lat, lon, target_date, args.mode, args.window)
        csv_path = csv_dir / f'{stem}.csv'
        df.to_csv(csv_path, index=False)
        outputs.append(str(csv_path))

    if save_chart:
        base_dir = Path(args.outdir)
        charts_dir = base_dir / 'charts'
        charts_dir.mkdir(parents=True, exist_ok=True)
        stem = _file_stem(lat, lon, target_date, args.mode, args.window)
        png_path = charts_dir / f'{stem}.png'
        try:
            fig.write_image(png_path, scale=2)
        except Exception as e:
            err_msg = str(e).lower()
            if 'kaleido' in err_msg or 'orca' in err_msg or 'image export' in err_msg:
                print('Error: PNG export requires kaleido. Install with: pip install kaleido', file=sys.stderr)
                sys.exit(1)
            raise
        outputs.append(str(png_path))

    if args.sky_view and save_chart:
        sky_fig = create_sky_view(
            times_48h, sun_alt_48h, moon_alt_48h, events_today,
            args, lat, lon, tz, target_date, moon_frac, moon_emoji,
        )
        if sky_fig is not None:
            base_dir = Path(args.outdir)
            charts_dir = base_dir / 'charts'
            charts_dir.mkdir(parents=True, exist_ok=True)
            stem = _file_stem(lat, lon, target_date, args.mode, args.window)
            sky_path = charts_dir / f'{stem}_skyview.png'
            try:
                sky_fig.write_image(sky_path, scale=2)
            except Exception as e:
                err_msg = str(e).lower()
                if 'kaleido' in err_msg or 'orca' in err_msg or 'image export' in err_msg:
                    print('Error: PNG export requires kaleido. Install with: pip install kaleido', file=sys.stderr)
                    sys.exit(1)
                raise
            outputs.append(str(sky_path))

    if outputs:
        print(f'Done: {args.mode} {target_date} -> {" | ".join(outputs)}')
    else:
        print(f'Done: {args.mode} {target_date} (no output saved; use --csv and/or omit --no-chart)')

if __name__ == '__main__':
    main()

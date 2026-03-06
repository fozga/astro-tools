# astro-tools

A collection of scripts and tools for planning photography of Sun and Moon rises and sets. Use them to scout locations, time your shots, and understand celestial conditions.

## Tools

### altitude_plot

Plots sky brightness, altitude, and apparent angular size of the Sun and Moon over time for a given location and date. Helps you see when twilight ends, when bodies cross the horizon, and how the Moon Illusion affects apparent size near the horizon.

**Output:** PNG charts (default) and optionally CSV data.

```bash
# Moon-focused plot for today (default location: Wrocław)
python altitude_plot.py --mode moon

# Sun plot for a specific date
python altitude_plot.py --mode sun --date 2025-06-21

# Zoom around sunrise
python altitude_plot.py --mode sun --window sunrise --lat 51.11 --lon 17.04

# Save both chart and CSV
python altitude_plot.py --mode moon --date 2025-03-06 --csv
```

**Options:** `--mode` (moon|sun), `--lat`, `--lon`, `--tz`, `--date`, `--window` (full|sunrise|sunset|moonrise|moonset), `--csv`, `--no-chart`, `--outdir`

---

*More tools coming soon.*

## Setup

### Requirements

- Python 3.10+ (for `zoneinfo`)
- Dependencies listed in `requirements.txt`

### Installation

```bash
# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate      # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running

```bash
# Run any tool directly
python altitude_plot.py --help
python altitude_plot.py --mode moon --date 2025-03-06
```

Output goes to `out_astro_models/` by default:
- `out_astro_models/charts/` — PNG plots
- `out_astro_models/csv/` — CSV data (when using `--csv`)

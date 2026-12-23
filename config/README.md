# config/

Site-specific configuration for CLIF extraction.

## Setup

Copy `config.example.py` to `config.py` **in this directory** and fill in your paths:

```bash
cp config/config.example.py config/config.py
```

Then edit `config/config.py`:

```python
# Root directory containing your CLIF 2.1.0 parquet files
CLIF_DIR = Path(r"C:\path\to\your\clif\2.1.0")

# Root for all generated outputs (the scripts create the subfolders below)
OUTPUT_ROOT = Path(r"C:\path\to\your\project")
```

The scripts create two per-site subfolders under `<OUTPUT_ROOT>/output/`:

- `patient_level_data_<SITE_NAME>/` — PHI intermediate (cohort/features parquet); **never shared**
- `upload_to_box_<SITE_NAME>/` — aggregate CSVs + plots; **share this folder** for federation

`config/config.py` is gitignored — it stays local and is never committed.

## Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `CLIF_DIR` | Yes | — | Root of CLIF 2.1.0 parquet tables |
| `OUTPUT_ROOT` | Yes | — | Root for generated outputs; per-site subfolders are created under `output/` |
| `LOCAL_TIMEZONE` | Yes | — | Site IANA time zone (e.g. `"America/Chicago"`); used only to report hour of day at vasopressin start in local time; 01 stops if it is missing or invalid |
| `TIMEZONE` | No | `"UTC"` | Must stay `"UTC"`; 01 stops on any other value |
| `TRAJECTORY_HOURS` | No | `120` | Max trajectory length per patient |
| `NE_WINDOW_HOURS` | No | `24` | NE start (t=0) must fall within ±this many hours of the infection anchor (abx/blood-culture event). Two-sided and inclusive |
| `MIN_NE_RECORDS` | No | `2` | Minimum NE administration records |
| `SOFA_THRESHOLD` | No | `2.0` | Retained for compatibility; **not** used as an inclusion criterion |
| `LACTATE_THRESHOLD` | No | `2.0` | Minimum lactate (mmol/L) — Sepsis-3 requires `>`, Rhee `>=` |
| `MAP_THRESHOLD` | No | `65.0` | MAP threshold (mmHg) |


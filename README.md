
# AERML — aerosol radiative effect from AERONET

- **Target**: broadband shortwave aerosol radiative forcing at the surface (BOA) and top of atmosphere (TOA), from the inversion product `FRC`. It exists only at the inversion (sky scan) times and is clear sky and instantaneous.
- **Features**: direct sun AOD, Angstrom exponent, precipitable water, SDA fine / coarse AOD, matched to the inversion time, plus sun geometry (SZA, day of year, Earth–Sun distance). No location.
- **Goal**: learn the forcing from direct sun inputs, then apply it at every direct sun time, where no inversion exists.

Domain: 0–50°N, 70°W–40°E (station selection only). Period: 2025.

## Layout

```
AERML/
├── 00_LOGs/                     run logs, one folder per execution script and per DataScheme
├── 01_REPORTS/plots/            check / report figures of every step
├── 02_DOCUMENTATION/            notes, papers, decisions
├── execution/
│   └── run_hpc_AER_RF_DS_2025.sh    runs the script sequence with a profile
└── process/
    ├── run_profiles/
    │   └── hpc_AER_RF_DS_2025.yaml  all options of one data scheme
    ├── helpers/                 shared functions (utils, ml_tools, eta ...)
    ├── side_data/
    │   ├── stations/            selected AERONET stations
    │   └── Models_evaluations/
    └── A0xx_*.py                processing sequence (to be written)
```

## Planned script sequence

| Script                         | Step                                                                  | Profile section                  |
|--------------------------------|-----------------------------------------------------------------------|----------------------------------|
| A011_Select_stations           | Stations in the domain with data in 2025                              | `Stations`                       |
| A012_Get_AERONET_DirectSun     | AOD + SDA all points into duckdb, checks, plots                       | `DirectSun`                      |
| A013_Get_AERONET_Inversions    | FRC (ALM + HYB) into duckdb, remove ALM/HYB duplicates                | `Inversions`, `InversionColumns` |
| A020_Init                      | Main table, one row per station and inversion time                    | `Init`                           |
| A030_Match_DirectSun           | Direct sun / SDA mean within ±10 min of each inversion                | `Match`                          |
| A034_Sun_geometry              | SZA, cos SZA, day of year, Earth–Sun distance, check against file SZA | `SunGeometry`                    |
| A040_Data_explore              | Distributions, target vs AOD / SZA, per station                       | —                                |
| A044_Data_split                | Split by station (or time block)                                      | `Models.Splits`                  |
| A045–A060                      | Variables processing, tuning, evaluation                              | `Features`, `Targets`, `Models`  |
| A070_Retrieve_DirectSun        | Apply the models to all direct sun times                              | `Retrieve`                       |

## Points to check before the first run

- `InversionColumns`: the forcing column names are a best guess. A013 should stop and print the headers if one is missing.
- `DirectSun.Level` / `Inversions.Scans`: Level 1.5 by default, since 2025 Level 2.0 may still be incomplete.
- Circularity: AERONET computes the forcing from AOD, SSA, asymmetry factor, surface albedo and SZA. AOD and SZA are also features, so high scores partly reproduce the AERONET RT model.
- Without location features the model cannot see the surface albedo, which matters most for TOA forcing over bright desert. `elevation_m` is in `DropCommon` and can be re-enabled.
- `Models.Splits.Method`: keep `station` or `time`; `random` leaks between inversions of the same station and day.
- `helpers/` is empty: copy or link `utils.py`, `eta.py`, `ml_tools.py` from DUSTR (`eumetsat_mod` only for `get_configs` / `parse_arguments`).


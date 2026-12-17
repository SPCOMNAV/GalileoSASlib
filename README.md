Galileo SASlib
==============

[![GitHub release](https://img.shields.io/github/v/release/SPCOMNAV/GalileoSASlib)](https://github.com/SPCOMNAV/GalileoSASlib/releases/latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25309588.svg)](https://doi.org/10.5281/zenodo.25309588)

Galileo SASlib is an open-source Python library for the end-to-end processing of the Galileo Signal Authentication Service (SAS). Its main functionalities include RECS retrieval and parsing, E6/E1 snapshot management, OSNMA TESLA key retrieval, RECS decryption, ECS correlation and detection, range authentication, and position computation.

The implementation follows the Galileo SAS Receiver Guidelines: cryptographic material handling, RECS / ECS unpacking, code-phase assist (ACAS), uncertainty propagation, and the E6C residual range authentication metric defined in the official SAS paper. The library has been validated with real time test recorded from a BladeRF over the E1 and E6 bands.

For live snapshots, the receiver clock is disciplined with NTP at acquisition time. For a discussion of the underlying signal model, see the Galileo SAS specification and the Galileo OSNMA Receiver Guidelines.

Supports Python 3.11 and 3.12 (required by the pinned package versions). Tested on Linux and Windows.

Galileo SASlib Features
---

### Features supported:

  * Acquisition of E1B/E1C and E6B public spreading codes (single-band and multi-band modes).
  * Decryption of the encrypted spreading sequence (ECS) from a RECS unitary using the corresponding OSNMA TESLA key.
  * Correlation of the decrypted ECS replica against the E6C component of a recorded IQ snapshot.
  * Per-PRN computation of the residual range authentication metric, with configurable σ and confidence level.
  * RECS aggregated-to-unitary parsing, RECS file selection by `target_epoch_override`, and KDI/subframe-aware TESLA key lookup.
  * Almanac-driven visibility filter and skyplot generation for the snapshot epoch.
  * Broadcast ephemerides download and parsing from ESA GSSC (hourly and daily RINEX-3).
  * Snapshot ingestion from local file or live recording through the BladeRF UI API.
  * Time-reference synchronization via NTP with configurable server and retry policy.
  * Uncertainty budget propagation: satellite clock, receiver clock and propagation jitter combined into a code-phase search window for the ACAS assist.
  * Snapshot-PVT estimation with ionospheric, multipath and hardware bias models.

### Cryptographic and authentication operations:

  * Validation of the RECS filename and header (provider, SVID, KDI, NChip, RTBA, ATOW).
  * AES-256-CTR decryption of the RECS body using the OSNMA TESLA key and the subframe-aligned P vector.
  * Subframe-aligned TESLA key lookup (KDI=0 / KDI=1 selection).
  * Re-export of the decrypted ECS as `.bin` chip stream for downstream blocks.
  * E6C authentication with the `gamma_auth` threshold (kappa × σ) per the SAS paper Eq. 14.

### Inputs supported:

  * E1 and E6 IQ snapshots in `sc16` 12-bit format (BladeRF, 20 MSPS default).
  * Aggregated RECS files (`.bin`) from GSC X01 (auto-decomposed into unitary `.RCS` files).
  * Individual unitary RECS files (`.RCS`).
  * OSNMA TESLA keys in JSON (simple `{epoch, osnma_key}` format), XML (OSNMAlib schema) or CSV.
  * Broadcast ephemerides in RINEX-3 navigation format (`.rnx` / `.rnx.gz`).
  * GSC Europa XML almanac.

### Future development:

  * Integration E5 band.
  * Standard outputs.
  * Spoofing algorithms implementation: MPD, VSS, SQM, C/n0, AGC.
  * Wiki page.
  

Documentation
---

  * This README file.
  * Block-level documentation lives in each `default_json/<BlockName>_schema.json` (declared inputs, outputs, UI fields and parameter descriptions).
  * General Galileo SAS documentation: [GSC website with the reference documents](https://www.gsc-europa.eu/electronic-library/programme-reference-documents). Look at the SAS Service Definition Document, the OSNMA ICD, and the OSNMA Receiver Guidelines.

Quick Run - Try it!
===

Requirements
---

All required Python libraries are listed in `requirements.txt`:

```
$ python -m venv .venv
$ source .venv/bin/activate        # Windows: .venv\Scripts\activate
$ pip install -r requirements.txt
```

Or install them directly with `pip`:

```
$ pip install numpy scipy matplotlib requests pycryptodome dash dash-bootstrap-components dash-mantine-components dash-diagram plotly kaleido Pillow SciencePlots paramiko
```

The AES backend can be either `pycryptodome` (default) or `cryptography`. Install only one. The optional extras `skyfield` (TLE-based skyplot) and `tikzplotly` (TikZ / LaTeX figure export) are only needed for those specific outputs. The per-PRN NeQuick-G ionospheric correction (`SatelliteAuthenticator.iono_correction = "nequick"`) needs `nequick`: v1.1.1 includes it in `requirements.txt`; from v1.2 onwards it is optional (`pip install --no-deps nequick==1.0.0`). Without it the authenticator falls back to a scalar ionospheric model.

Once installed, launch the graphical interface with `python SASgraphicInterface.py` (then open http://127.0.0.1:8050), or run a saved pipeline configuration headless with `python scripts/run_pipeline.py <config.json>`. A relative path is looked up in `pipeline_configs/` first and then in the current directory.

Graphical interface
---

The recommended way to run Galileo SASlib is through the graphical interface launcher.

```
$ python SASgraphicInterface.py
```

Open `http://127.0.0.1:8050` in a browser. The interface shows the 13 pipeline blocks as nodes in a flow diagram. The flow:

1. Click a block to open its configuration form, or use **Import Config** to load a saved pipeline JSON from `pipeline_configs/`.
2. Configure each block (RF paths, RECS/TESLA sources, integration times, Doppler search, σ values...).
3. Press **Start pipeline** and observe progress in the terminal panel.
4. Inspect block outputs, correlation profiles and the E1B vs E6B comparison plot in the result panels.

Pipeline configurations can be exported as JSON snapshots from the GUI for later reruns.

Processing a dataset offline
---

Available in v1.1.1 and from v1.2.1 onwards.

A recorded dataset can be reprocessed without a network connection with the configuration files distributed with it. The steps below use the GalileoSAS-ION2026 dataset. Each configuration file is tied to one release, given in its name (`<session>_saslib_v<release>.json`):

| Session | Release | Result |
| --- | --- | --- |
| `E14_2026-06-20`, `E18_2026-06-23` | v1.1.1 | range authentication of one satellite (no position is computed) |
| `PVT_2026-09-16` | v1.2.1 | range authentication of five satellites, PVT and position-level check |

1. Get the release of the session and install its pinned packages (this step needs a connection). Use a separate virtual environment for each release, because the package versions are different. The reference results were generated with Python 3.12.10 on Windows 11.

   ```
   $ git clone --branch v1.1.1 https://github.com/SPCOMNAV/GalileoSASlib.git
   $ cd GalileoSASlib
   $ python -m venv .venv
   $ source .venv/bin/activate        # Windows: .venv\Scripts\activate
   $ pip install -r requirements.txt
   ```

2. Create a `data/` folder in the repository root and copy the session folder into it (for example, `data/E14_2026-06-20/`), keeping its structure. The paths in the configuration files are relative to the repository root.

3. Run the configuration file from the repository root:

   ```
   $ python scripts/run_pipeline.py data/E14_2026-06-20/config/E14_2026-06-20_saslib_v1.1.1.json
   ```

   Each June session (one satellite, 100 ms) takes a few minutes on a laptop, and the PVT session (13 satellites, 250 ms) about 20 minutes. Without a connection, some blocks log a warning (an NTP server and, in v1.1.1, the GSC website for an additional RECS file) and the run continues with the local files. In the June sessions the PVTComputation block reports that there are not enough satellites, which is expected with one satellite. The background tiles of the HTML position map also need a connection, the solution does not.

   The message `[TESLAkeyManagement] Error fetching keys: OSNMAlib JSON should be an array of subframes` is also expected: that block only reads the native OSNMAlib format, and RECSDecryption reads the key file of the session directly.

4. Compare the outputs with the reference results of the session:

| Dataset | Output of the run |
| --- | --- |
| `<session>_saslib_v<release>_correlation.json` | `executions/<run_id>/correlation_results.json` |
| `<session>_saslib_v<release>_authentication.json` | `results/authentication/authentication_<timestamp>.json` |
| `<session>_saslib_v1.2.1_position.json` | `results/datasetION/pvt/pvt_snapshot_<timestamp>.json` (solution in `ct_prange.llh`, protection levels in `apl`); the position error is printed in the log |
| Figures (`ecs_correlation_PRN<n>`, `e1b_e6c_peak_comparison_PRN<n>`) | `executions/<run_id>/plots/` |

`generated_at_utc` always differs, and the last digits of the numerical values can change with the platform and the package versions. The authentication test uses `delta_meters` and `gamma_auth_meters`; the absolute `code_delay_*` values are referred to the start of the search window.

The figure PDFs compiled from LaTeX need `pdflatex` (TeX Live or MiKTeX); without it the matplotlib PDF is written instead.

To process another recorded dataset, start from one of these configuration files and change the inputs:

  * `ConfigInit.rf_input_path_e1` / `rf_input_path_e6`, `recs_directory`, `tesla_file_path`: snapshots, RECS files and TESLA keys.
  * `AlmanacManagement.local_almanac_file`, `EphemeridesManagement.local_ephemerides_file`: almanac and RINEX navigation file (its header also provides the NeQuick-G coefficients).
  * **Since v1.2** `SatelliteAuthenticator.local_ionex_file`: IONEX map.
  * **Since v1.2** `PVTComputation.weather_pressure_hpa`, `weather_temperature_c`, `weather_humidity_pct`: surface weather for the tropospheric model.

Programmatic execution
---

Blocks can also be driven directly without the GUI:

```python
from SASpipeline import PIPELINE_ORDER, get_module_run_pipeline
from utils.pipeline_configs import load_pipeline_config, apply_pipeline_config

cfg = load_pipeline_config("my_config.json")
apply_pipeline_config(cfg)
# Drive the executor (see utils/executor.py) or run blocks individually.
```

Site / deployment configuration
---

Available from v1.2 onwards.

Everything that depends on **where** the platform runs — not on the algorithm —
is resolved by `utils/site.py` from a single optional file, so moving the
receiver to another location requires **no code edits**:

1. Environment variables `SASLIB_<KEY>` (highest priority, e.g. `SASLIB_DATASET_NAME`)
2. `site_config.json` at the repo root (copy `site_config.example.json`)
3. Built-in fallbacks (the current UAB deployment values)

Keys: `dataset_name` (default `data/<name>` + `results/<name>` roots),
`reference_latitude/longitude/altitude_m` (fallback receiver location when
neither the module config nor the snapshot filename provides one),
`bladerf_api_base_url` (Blade_UI recording station, used when
`SnapshotRecording.api_base_url` is empty), `sas_server_base_url`, `ssh_jump_host`, `recs_capable_prns` (explicit override
only; by default the RECS-capable set is `ConfigInit.svid_encrypted`, the single
list of encrypted PRNs). Per-run inputs (RF paths, PRNs, RECS/TESLA sources)
stay in the pipeline configs.

Pipeline
===

The execution order is fixed (see `SASpipeline.PIPELINE_ORDER`); it may change during the initial phase of the service:

```
ConfigInit
TimeReferenceSynchronizer
AlmanacManagement
BGDandRECSdownloader
BGDandRECSparser
UncertaintyModule
SnapshotRecording
TESLAkeyManagement
RECSDecryption
SignalCorrelation
EphemeridesManagement
SatelliteAuthenticator
PVTComputation
```

Each block exposes a uniform `run_pipeline(config, inputs, globals, logger)` entry point that returns `{outputs, artifacts, summary, data}` and declares `__contract_version__ = "1.0"`. The schema-driven executor at `utils/executor.py` wires `consumes` / `produces` keys between blocks and validates contract versions at runtime.

Project Layout
===

| Path | Purpose |
|------|---------|
| `modules/` | One file per pipeline block (`Module_<Name>.py`) plus the `correlation/` sub-package |
| `default_json/` | Block schemas (inputs, outputs, defaults, UI fields) |
| `config_json/` | Editable per-block configuration consumed at runtime |
| `ui/` | Dash-based graphical interface (callbacks, components, services) |
| `utils/` | Shared helpers: schema-driven executor, paths, GST/UTC conversions, BladeRF API |
| `SASpipeline.py` | Module registry, pipeline order, snapshot/save helpers |
| `SASgraphicInterface.py` | Launcher for the Dash UI |

Galileo SASlib Configuration Options
===

Each block reads its JSON config from `config_json/<BlockName>.json`. Schemas live in `default_json/<BlockName>_schema.json` and declare:

  * `consumes` / `produces` — context keys exchanged with upstream / downstream blocks.
  * `parameters` — editable fields, types, defaults, and UI rendering hints.
  * `execution` — parallelism guards and required-when conditions.

Pipeline-level snapshots (the full set of 13 block configurations plus run metadata) can be exported and re-imported through the GUI's *Save / Import Config* actions, or programmatically through `utils.pipeline_configs`. The same JSON format is used by the snapshots stored under `executions/<run_id>/execution.json`.

The most relevant parameters at the user level are:

  * `ConfigInit.gst_start_time_sec`: GST seconds at the start of the IQ snapshot (mandatory for replayed snapshots).
  * `ConfigInit.svid_to_search`: comma-separated PRN list, or `auto` to use the almanac-visible set.
  * `ConfigInit.svid_encrypted`: PRNs for which the E6C correlation must use the decrypted ECS.
  * `ConfigInit.rf_input_path_e1` / `rf_input_path_e6`: paths to the recorded IQ files.
  * `RECSDecryption.target_epoch_override`: GST epoch of the RECS unitary to decrypt; the parser picks the matching `.RCS` file automatically.
  * `SignalCorrelation.start_sample`, `num_samples`: window of the IQ snapshot to process.
  * `SignalCorrelation.ni_periods_e6`, `ni_periods_aux`: non-coherent integration depth for E6 and auxiliary (E1) bands.
  * `SignalCorrelation.doppler_min_hz`, `doppler_max_hz`, `doppler_step_hz`: coarse Doppler search range and grid.
  * `UncertaintyModule.satellite_clock_uncertainty_ms`, `receiver_clock_uncertainty_ms`, `propagation_uncertainty_ms`: per-component code-phase uncertainty (combined into `total_uncertainty_ms`).
  * `SatelliteAuthenticator.kappa`, `confidence_level_percent`: authentication threshold parameters.
  * **Since v1.2** `PVTComputation.pvt_satellite_policy`: which E1-B measurements enter the snapshot PVT — `all`, `authenticated_first` (SAS-authenticated PRNs carry the solution; public PRNs, never a failed one, are added by elevation only until `min_satellites`), `authenticated_only` or `manual` (`pvt_prn_list`). `min_elevation_deg` applies to every policy; the I/NAV health word is decoded per signal (only the E1-B bits reject a satellite).
  * **Since v1.2** `PVTComputation.apl_enabled`, `apl_pfa`, `apl_e6_source`, `apl_min_elevation_deg`: Authentication Protection Level (Ramírez 2026, `utils/apl.py`): WLS covariance of the E1 solution, a second solution on the E6 code phases (`auto` = E6-C/ECS when ≥4 are available, else public E6-B, never mixed), PL_SAS, the E1–E6 bias d_SAS, APL_SAS = PL_SAS + d_SAS and the position-level verdict (d_SAS < PL_SAS). Drawn as a green/red circle on the PVT map (CARTO tiles).

Logging
---

Each block logs through the shared `console_log` helper, which routes both to the terminal and to the GUI log panel. Block results are persisted to `executions/<run_id>/`, including:

  * `execution.json` — the full pipeline configuration used for the run.
  * `plots/` — correlation HTML / PNG plots produced by the SignalCorrelation block.
  * **v1.1.1, and since v1.2** `correlation_results.json` — the per-PRN measurements (Doppler, interpolated peak, PPSP, C/N0 per band). In v1.1.1 and since v1.2.1, `cn0_dbhz` is `null` when the C/N0 estimator has no finite result; this means "not estimable", not 0 dB-Hz and not "no signal" (`ppsp_db` and `snr_output_db` still describe the peak). Since v1.2 the PVT/APL can be re-run offline from this file: `python scripts/run_pvt_offline.py <run_id> [--rinex FILE]`.
  * Per-block intermediate artifacts (decrypted ECS, parsed unitary RECS files, etc.).

The authentication result for each PRN is written to `results/authentication/authentication_<timestamp>.json`. In v1.1.1 and since v1.2.1, its overall fields are `generated_at_utc` (when the result was generated, not when the snapshot was captured) and `all_evaluated_ranges_authenticated` (every evaluated range passed the test). It is a range-level verdict; the position-level verdict, available since v1.2, is `apl.position_authenticated` in the PVTComputation output.

Authors and contributors
===

Galileo SASlib has been developed by the Signal Processing for Communications and Navigation (SPCOMNAV) research group at Universitat Autònoma de Barcelona (UAB), in collaboration with KU Leuven and the European Commission.

### Core developers

  * Rafael Terris-Gallego
  * Oscar Sarda-Martin
  * Aleix Galan-Figueras

### Scientific and technical contributors

  * Enrique Takiguchi-Medina
  * José A. López-Salcedo
  * Gonzalo Seco-Granados
  * Ignacio Fernandez-Hernandez

Citation
===

If you use Galileo SASlib in your research, please cite the corresponding software release using its version-specific DOI. Citation metadata are provided in [CITATION.cff](CITATION.cff).

The following publication describes the architecture and initial experimental validation of Galileo SASlib.

R. Terris-Gallego, O. Sarda-Martin, E. Takiguchi-Medina, A. Galan-Figueras, J. A. López-Salcedo, G. Seco-Granados, and I. Fernandez-Hernandez, “SASlib: An Open Python Library for Galileo Signal Authentication Service (SAS),” *2026 12th Workshop on Satellite Navigation Technologies (NAVITEC)*, 2026. [DOI: 10.1109/NAVITEC202669090.2026.11692550](https://doi.org/10.1109/NAVITEC202669090.2026.11692550).

Contact
===

For questions regarding Galileo SASlib, please contact any of the core developers.

  * Rafael Terris-Gallego — <rafael.terris@uab.cat>
  * Oscar Sarda-Martin — <oscar.sarda@autonoma.cat>
  * Aleix Galan-Figueras — <aleix.galan@kuleuven.be>

Bug reports and feature requests can be submitted through [GitHub Issues](https://github.com/SPCOMNAV/GalileoSASlib/issues).

License
===

Galileo SASlib is distributed under the European Union Public Licence, version 1.2 (EUPL-1.2). See [LICENSE](LICENSE) for the full license text.

Disclaimer
===

Galileo SASlib is provided for research, education, and integration purposes. Users use it at their own risk, without any guarantee or liability from the code authors or the Galileo signal provider.

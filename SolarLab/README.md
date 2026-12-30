# SolarLab · Perovskite device characterization

SolarLab analyzes photovoltaic current density–voltage (J–V) sweeps, compares scan directions and tracks changes in performance over time. The included study contains 4,935 measurements across 35 sweeps, three perovskite cells and six dates.

[Download the interactive report](https://github.com/dddinh19/applied-ml-portfolio/raw/refs/heads/main/SolarLab/reports/SolarLab.html) · [Review the 35 scans](reports/scans.csv) · [Compare scan pairs](reports/pairs.csv)

Save the HTML file and open it in a browser. Select a point to examine its J–V curve, power curve, fit residuals and screening results. The report runs offline.

![Forward peak power through time, plus measured J–V curves for D1_P2 on the first and last dates](docs/overview.png)

## Reproduce the analysis

From a checkout of this repository, use Python 3.11 for SolarLab. The example writes to a new directory so the bundled reference results remain unchanged.

```sh
cd SolarLab
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m solarlab --demo-images --output reports-local
.venv/bin/python -m pytest -q
```

Open `reports-local/SolarLab.html` after the run. Use `.venv/bin/python -m solarlab --help` for all options. On Windows substitute `.venv\Scripts\python.exe` for the interpreter. Choose a separate output directory per experiment. Repeating a run replaces same-named results.

## Findings from the bundled measurements

Between 17 January 2022 and 12 April 2023, measured peak power density fell by 21.8%, 21.2% and 21.3% in the forward sweeps of D1_P1, D1_P2 and D1_P4 respectively. The largest individual drop from the initial forward sweep occurred earlier, on 12 October 2022 for D1_P1 (27.0%). The trajectory matters when choosing a follow-up measurement.

| D1_P2 · forward | 17 Jan 2022 | 12 Apr 2023 |
|---|---:|---:|
| Open-circuit voltage (V) | 1.1486 | 1.0442 |
| Short-circuit density (mA/cm²) | 20.58 | 19.67 |
| Measured peak (mW/cm²) | 17.619 | 13.881 |
| Fill factor | 74.55% | 67.59% |
| Fitted series resistance (Ω·cm²) | 2.24 | 2.21 |
| Fitted shunt resistance (Ω·cm²) | 895 | 420 |
| Apparent resistance near short circuit (Ω·cm²) | 1,520 | 476 |

The fitted series resistance barely changed. Lower shunt and low-voltage apparent resistance support a follow-up dark J–V measurement near zero bias. Repeating both directions under controlled conditions would help distinguish leakage from scan-history effects. These measurements cannot establish a unique failure mechanism.

The example thresholds flag 21 scans for review and leave 14 as PASS. None failed electrical extraction. All 35 single-diode fits converged. 17 scan pairs support hysteresis comparisons. D1_P4 on 17 January 2022 lacks REV. A reverse scan of that cell on 12 October 2022 is stored with ascending voltage. SolarLab keeps its original label and flags the observation.

## Input contract

Use one CSV row per unique cell, date and direction. This small example illustrates the schema. A real fit needs more samples.

```csv
cell_id,meas_time,scan,v,j
EXAMPLE,2026-01-01,FOR,"[-0.1,0.0,0.5,1.0]","[-20.2,-20,-16,2]"
```

- Use ISO dates, FOR or REV, and two equal-length JSON arrays. Keep adjacent voltage and current samples paired. Each voltage occurs once within a monotone sweep.
- Enter voltage in V and raw density in mA/cm², negative during generation. The parser preserves the raw current and computes positive output density. Convert other instrument conventions before import.
- Use one acquisition per cell, day and direction. Identifiers must distinguish repeated devices or conditions. A missing direction can be detected for a recorded cell/day. Detecting an entirely unrecorded cell/day would require a measurement schedule.
- For the exact bundled file only, the documented 1 sun setting gives nominal illumination of 100 mW/cm² and the expected count is 141. For other files, pass these settings if known. Unknown irradiance leaves PCE blank. A single CLI value applies to every sweep in a run.

```sh
./run.sh --input data/outdoor_jvs.csv --output reports-study \
    --expected-points 141 --irradiance 100 --rules rules.example.json
```

Optional inputs are covered in [imaging](docs/imaging.md) and [independent evaluation](docs/evaluation.md). Add `--images manifest.csv` or `--labels labels.csv --fp-cost 1 --fn-cost 10` to a run with your own files. Neither a labeled benchmark nor a matched optical dataset is included.

## How a scan becomes a decision

1. **Ingestion and quality checks** · Malformed or ambiguous records go to a rejection log. Repeated voltages, nonmonotone sweeps, ambiguous intercepts or missing zero coverage prevent reliable extraction. Valid single sweeps remain usable without a partner.
2. **Performance** · Use exact samples or one bracketing segment for Jsc and Voc, with no extrapolation. The highest sampled VJ in the power quadrant gives the primary maximum power point (MPP). A separate estimate maximizes the quadratic power on linear segments. FF is a fraction. PCE is a percentage.
3. **Resistance** · Fit a five-parameter single-diode model over the whole sweep using bounded multistart least squares in log parameters. Each point gets equal weight. The solver evaluates the implicit equation with Wright omega. A ±50 mV line fit estimates apparent differential resistance independently. Inspect residuals and fit status before interpreting parameters.
4. **Shape and history** · Compare directions only over overlapping output ranges. Report HI as 100 × (Pmax,REV / Pmax,FOR − 1). Check whether negative slopes flatten over 50 mV near Voc with multiple window widths. Baselines use the earliest electrically usable date for each cell and direction, including reviewable scans.
5. **Triage** · PASS means no review criterion triggered. REVIEW requests inspection. FAIL marks a scan that cannot yield trustworthy electrical metrics. Example rules include FF below 0.70, apparent resistance near short circuit below 600 Ω·cm², absolute HI over 3%, power loss over 15% or fit RMSE over 0.5 mA/cm². Other checks cover acquisition, shape and image quality. A separate nearest-neighbor score ranks isolated sweeps. It cannot establish the defect rate.

These configurable limits illustrate screening. Independent labels and an agreed error cost are needed to validate them. Never use the example results as a manufacturing release decision.

## Files produced

| File inside the output directory | Contents |
|---|---|
| SolarLab.html | Interactive time trends, scan and fit explorer, reasons and sortable results |
| summary.json | Input checksum, protocol, rules, batch counts and optional cost evaluation |
| measurements.csv | Paired raw and output samples with fitted current and residuals |
| quality.csv, rejected.csv | Scan checks and input records excluded before analysis |
| performance.csv | Measured performance, interpolated peak and extraction errors |
| scans.csv | Full scan-level evidence, decisions, follow-up actions and ranking |
| pairs.csv | Direction counts, matched ranges, peak difference and hysteresis |
| trends.csv | Changes from the same cell and direction's earliest usable measurement |
| images.csv, images/ | Optional camera statistics, calibrated maps and previews |
| image_demo/ | Synthetic optical signals, masks, region summaries and images when requested |

## Data and provenance

Source · [Chakar et al., HZB Data Service, 2025](https://doi.org/10.5442/ND000013), [outdoor_jvs.csv](https://data.helmholtz-berlin.de/pub/ND000013/outdoor_jvs.csv), CC0. The cells aged outdoors. The J–V sweeps were acquired under a solar simulator at nominal 1 sun and 25 °C. The [batch summary](reports/summary.json) records the input checksum and nominal test conditions. Fitted values have no independent resistance measurement for validation. The optical example uses deliberately simulated signals and never joins to an HZB device.

# PL and EL measurements

The bundled HZB table contains J–V scans only. No image results should be assigned to those scans without independently matched images. Keep the synthetic example in a separate output directory.

## Try the controlled example

From the project root, using the project environment, run the following in Python.

```python
from solarlab.imaging import run_demo

report = run_demo("reports/image_demo")
print(report[["active_pixels", "quenching_valid_pixels", "common_pixels"]])
```

Open `synthetic.png` alongside `synthetic_regions.csv`. The two photoluminescence (PL) maps share a color scale. Electroluminescence (EL) has its own scale because the source is electrical injection. Gray pixels lie outside the cell or have an invalid measurement.

| Region | Common pixels | Open-circuit PL (counts/ms) | Short-circuit PL (counts/ms) | PL drop | EL relative to A |
|---|---:|---:|---:|---:|---:|
| A | 3,253 | 1,000 | 200 | 80% | 100% |
| B | 377 | 250 | 200 | 20% | 25% |
| C | 630 | 1,000 | 800 | 20% | 25% |

These are region medians over the same valid pixels. A and B have equal final PL despite different starting intensities. B and C have equal PL drops and relative EL. Compare their open-circuit maps before interpreting the weak signal. For B, check illumination and optical losses. For C, inspect contacts and charge transport. These comparisons suggest follow-up measurements and do not establish a failure mechanism.

The example deliberately shifts frames, doubles the short-circuit exposure and introduces saturation and a weak denominator. With 4,264 active pixels, 4,261 permit a PL ratio and 4,260 also have EL. The expected status is `review`. The demo writes a replayable `synthetic_manifest.csv`, raw NPY frames, an active mask, a calibrated NPZ archive and two summary tables.

## Analyze your own measurements

Create a CSV with one row per unique `cell_id,meas_time` matching the text in the electrical dataset. Paths can be absolute or relative to the CSV. Use linear, single-channel numeric NPY files or single-frame grayscale images such as 16-bit TIFF. Supply raw data rather than color-rendered heat maps. Example values below illustrate the file format.

```csv
cell_id,meas_time,oc,oc_ms,oc_dark,oc_sat,sc,sc_ms,sc_dark,sc_sat,el,el_ms,el_dark,el_sat,pl_matched,oc_floor,mask
EXAMPLE_1,2026-01-01,oc.tif,1,dark_oc.tif,4095,sc.tif,2,dark_sc.tif,4095,el.tif,1,20,4095,true,10,active.npy
```

```python
from solarlab.imaging import analyze_images

images = analyze_images("my_data/manifest.csv", "reports/optical")
print(images[["cell_id", "meas_time", "image_status", "image_reason"]])
# A single optical capture can accompany both scan directions.
combined = performance.merge(
    images, how="left", on=["cell_id", "meas_time"], validate="many_to_one"
)
```

Here `performance` is the electrical summary table. A missing match remains missing. If several captures exist on the same date, use a shared finer timestamp or choose a documented capture before importing. The loader rejects ambiguous or empty keys. Use a fresh output folder for each analysis.

| Field | Meaning |
|---|---|
| `oc`, `sc`, `el` | Image paths for PL at open circuit, PL at short circuit and EL under forward bias. Supply at least one. |
| `*_ms`, `*_dark`, `*_sat` | Required for each supplied channel. Exposure in ms, dark offset in counts or matching dark-frame path, and first saturated raw count. Use an exposure-matched dark frame. |
| `*_dy`, `*_dx` | Optional integer shifts **to apply** to each image. Positive moves down or right. Zero assumes registered data. Measure shifts independently using fiducials. Borders are discarded. |
| `mask` | Optional geometric active-area mask after alignment. Finite positive pixels are active. Default is the full frame. All arrays must have the same shape. |
| `pl_matched` | Set to true only after checking common PL excitation, gain, optics, linearity, and registration. Otherwise no quenching is reported. |
| `oc_floor` | For matched PL, specify the minimum reliable open-circuit signal in counts/ms using a noise measurement. Zero excludes nonpositive values only. |
| `dark_fraction` | Optional ratio strictly between 0 and 1 for the dark-region threshold. Default 0.70 is a teaching example and needs calibration for each measurement setup. |

## Read the result

- Each channel is dark-subtracted in floating point, divided by exposure, aligned and masked. Saturated or nonfinite pixels are excluded. A defect inside the active area should remain inside the mask.
- The coefficient of variation (CV) is the population standard deviation divided by the mean over valid pixels. Dark pixels fall below the selected fraction of that channel's median. Regions use shared edges, so diagonally touching pixels remain separate. A uniform brightness loss can leave CV and relative dark fraction unchanged. Check mean signal too.
- Per-pixel PL quenching is `1 - PL_SC / PL_OC` where both frames are valid and PL at open circuit exceeds the floor. Interpret 0.8 as an 80% reduction in camera signal. Do not infer a collection efficiency from this value. Negative results are retained. Cross-channel comparisons use pixels valid in both PL and EL.
- The returned DataFrame reports one status per capture. `ok` means these input checks passed. `review` indicates missing channels, unconfirmed PL matching, weak signals or exclusions. `invalid` records a failed image set and the reason. These are image quality checks, separate from the device assessment.
- Each valid or reviewable row links to a PNG and a same-stem NPZ. The archive contains `active` and available `pl_oc`, `pl_sc`, `el`, `quenching` arrays. Missing pixels are NaN. Original rates are preserved in the archive even when the plot clips negative rates at zero.

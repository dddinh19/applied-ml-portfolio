"""Quantitative PL/EL maps. Input contract and quality controls in docs/imaging.md."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import label

KEYS = ["cell_id", "meas_time"]
CHANNELS = {"oc": "pl_oc", "sc": "pl_sc", "el": "el"}


def _read(path):
    """Preserve linear values, including 16-bit camera counts."""
    if path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            if image.mode == "P" or getattr(image, "n_frames", 1) != 1:
                raise ValueError(f"Expected a grayscale frame in {path.name}")
            array = np.asarray(image)
    if array.ndim != 2 or not array.size or array.dtype.kind not in "buif":
        raise ValueError(f"Expected a numeric 2D frame in {path.name}")
    return array.astype(float)


def _shift(array, dy, dx):
    """Map a moving frame to the reference grid without wrapping the edges."""
    rows, cols = array.shape
    if abs(dy) >= rows or abs(dx) >= cols:
        raise ValueError("Shift puts the entire image outside the frame")
    result = np.full(array.shape, np.nan)
    src_y = slice(max(0, -dy), min(rows, rows - dy))
    src_x = slice(max(0, -dx), min(cols, cols - dx))
    result[max(0, dy):rows + dy, max(0, dx):cols + dx] = array[src_y, src_x]
    return result


def _channel(row, channel, root):
    raw = _read(root / row[channel])
    exposure = float(row[f"{channel}_ms"])
    ceiling = float(row[f"{channel}_sat"])
    if not (0 < exposure < np.inf and 0 < ceiling < np.inf):
        raise ValueError(f"Invalid {channel} exposure or saturation limit")
    dark = row[f"{channel}_dark"]
    try:
        background = float(dark)
    except ValueError:
        background = _read(root / dark)
        if background.shape != raw.shape:
            raise ValueError(f"Dark frame shape mismatch for {channel}")
    signal = (raw - background) / exposure
    signal[(raw >= ceiling) | (background >= ceiling) | ~np.isfinite(signal)] = np.nan
    dy = int(row.get(f"{channel}_dy") or 0)
    dx = int(row.get(f"{channel}_dx") or 0)
    return _shift(signal, dy, dx)


def _uniformity(image, threshold_fraction):
    """Use all valid pixels in the active area, including genuinely dark regions."""
    valid = image[np.isfinite(image)]
    if not valid.size:
        raise ValueError("No valid pixels inside the active area")
    # A strongly quenched SC image can be near zero. Q remains meaningful
    # where OC is strong even if relative SC uniformity cannot be estimated.
    if np.median(valid) <= 0 or valid.mean() <= 0:
        return dict(valid_pixels=valid.size, mean_counts_ms=valid.mean(), cv=np.nan,
                    dark_fraction=np.nan, dark_clusters=np.nan, largest_dark_pixels=np.nan)
    threshold = np.median(valid) * threshold_fraction
    # scipy.ndimage.label uses four connected neighbours in two dimensions.
    labels, n_clusters = label(image < threshold)
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "valid_pixels": valid.size,
        "mean_counts_ms": valid.mean(),
        "cv": valid.std() / valid.mean(),
        "dark_fraction": np.mean(valid < threshold),
        "dark_clusters": n_clusters,
        "largest_dark_pixels": int(sizes.max(initial=0)),
    }


def _plot(maps, path, title, regions):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10, 7.8), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(title, fontsize=15, weight="bold", color="#142f43")
    pl_max = max([1] + [np.nanmax(v) for k, v in maps.items() if k.startswith("pl_")])
    panels = [
        ("pl_oc", "PL · Open circuit"), ("pl_sc", "PL · Short circuit"),
        ("quenching", "PL quenching"), ("el", "EL · Forward bias"),
    ]
    for ax, (key, heading) in zip(figure.subplots(2, 2).flat, panels):
        ax.set_axis_off()
        ax.set_title(heading, color="#142f43", loc="left")
        if key not in maps:
            ax.text(.5, .5, "Unavailable", ha="center", transform=ax.transAxes)
            continue
        data = maps[key]
        palette, lower, upper, unit = "viridis", 0, pl_max, "counts/ms"
        if key == "quenching":
            data = 100 * data
            palette, unit = "coolwarm_r", "%"
            lower, upper = min(0, np.nanmin(data)), max(100, np.nanmax(data))
        elif key == "el":
            palette, upper = "magma", max(1, np.nanmax(data))
        im = ax.imshow(data, cmap=palette, vmin=lower, vmax=upper, interpolation="nearest")
        im.cmap.set_bad("#e2e8ef")
        figure.colorbar(im, ax=ax, shrink=.76, label=unit)
        if regions is not None:
            for name in "ABC":
                y, x = np.where(regions == name)
                ax.text(x[0] + 2, y[0] + 3, name, fontsize=9, color="white",
                        bbox={"facecolor": "#152c44", "edgecolor": "none", "pad": 1.5})
    figure.savefig(path, dpi=135)
    figure.clear()


def _analyze(row, root, out, stem, regions=None):
    frames = {name: _channel(row, key, root)
              for key, name in CHANNELS.items() if row.get(key)}
    if not frames:
        raise ValueError("Supply at least one PL or EL frame")
    shape = next(iter(frames.values())).shape
    roi = _read(root / row["mask"]) if row.get("mask") else np.ones(shape)
    if roi.shape != shape or any(frame.shape != shape for frame in frames.values()):
        raise ValueError("Frame and active mask sizes must match")
    active = np.isfinite(roi) & (roi > 0)
    threshold = float(row.get("dark_fraction") or 0.7)
    if not active.any() or not 0 < threshold < 1:
        raise ValueError("Empty active area or invalid relative dark threshold")
    stats = {"active_pixels": int(active.sum()), "dark_threshold_ratio": threshold}
    warnings = []
    for name, frame in frames.items():
        frame[~active] = np.nan
        values = _uniformity(frame, threshold)
        stats.update({f"{name}_{k}": v for k, v in values.items()})
        if not np.isfinite(values["cv"]):
            warnings.append(f"{name} too weak for relative uniformity")
        if values["valid_pixels"] < stats["active_pixels"]:
            warnings.append(f"{name} excluded pixels")
    if "pl_oc" in frames and "pl_sc" in frames:
        if row.get("pl_matched", "").lower() in {"true", "1", "yes"}:
            floor = float(row["oc_floor"])
            if not 0 <= floor < np.inf:
                raise ValueError("oc_floor must be finite and nonnegative")
            oc, sc = frames["pl_oc"], frames["pl_sc"]
            valid = (oc > floor) & np.isfinite(sc)
            stats["quenching_valid_pixels"] = int(valid.sum())
            if valid.any():
                q = np.full(shape, np.nan)
                q[valid] = 1 - sc[valid] / oc[valid]
                frames["quenching"] = q
                stats["quenching_median"] = np.median(q[valid])
                stats["quenching_negative_fraction"] = np.mean(q[valid] < 0)
                if "el" in frames:
                    common = valid & np.isfinite(frames["el"])
                    stats["common_pixels"] = int(common.sum())
                    if common.any():
                        stats["el_common_median_counts_ms"] = np.median(frames["el"][common])
                    else:
                        warnings.append("No common PL and EL pixels")
            else:
                warnings.append("No PL pixels meet the signal floor")
            if np.any(active & (oc <= floor)):
                warnings.append("Weak PL denominator")
        else:
            warnings.append("Matched PL conditions unconfirmed")
    else:
        warnings.append("Missing PL pair")
    if "el" not in frames:
        warnings.append("Missing EL")
    title = ("Synthetic example   /   PL and EL maps" if regions is not None
             else f"{row['cell_id']}   /   {row['meas_time']}")
    _plot(frames, out / f"{stem}.png", title, regions)
    np.savez_compressed(out / f"{stem}.npz", active=active, **frames)
    return dict(stats, image_map=f"{stem}.png", image_status="review" if warnings else "ok",
                image_reason=" | ".join(warnings))


def analyze_images(manifest_path, output_dir):
    """Process each unique cell/date independently. Invalid sets retain an explicit reason."""
    source, out = Path(manifest_path), Path(output_dir)
    manifest = pd.read_csv(source, dtype=str, keep_default_na=False)
    if manifest.empty or not set(KEYS).issubset(manifest):
        raise ValueError("Image manifest requires cell_id, meas_time and at least one row")
    for name in KEYS:
        manifest[name] = manifest[name].str.strip()
    if manifest[KEYS].eq("").any().any() or manifest.duplicated(KEYS).any():
        raise ValueError("Image manifest needs unique, nonempty cell/date keys")
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, row in enumerate(manifest.to_dict("records"), 1):
        record = {key: row[key] for key in KEYS}
        try:
            record.update(_analyze(row, source.parent, out, f"image_{i:04d}"))
        except (KeyError, ValueError, OSError, EOFError) as exc:
            record.update(image_status="invalid", image_reason=str(exc))
        records.append(record)
    result = pd.DataFrame(records)
    for metric in ["pl_oc_cv", "pl_oc_dark_fraction", "quenching_median", "el_cv", "image_map"]:
        if metric not in result:
            result[metric] = np.nan
    return result


def run_demo(output_dir):
    """Simulate the three regions in C11.3 and exercise the same calibration as live data."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    regions = np.full((64, 96), "")
    regions[6:58, 7:89] = "A"
    regions[15:28, 13:42] = "B"
    regions[29:50, 50:80] = "C"
    active = regions != ""
    np.save(out / "active.npy", active)
    row = dict(cell_id="SYNTHETIC_DEMO", meas_time="simulation", mask="active.npy",
               pl_matched="true", oc_floor=10)
    # Rates in counts/ms. SC has twice the exposure and a different sensor offset.
    for key, rates, ms, dy, dx in [
        ("oc", [1000, 250, 1000], 1, 0, 0),
        ("sc", [200, 200, 800], 2, 2, -3),
        ("el", [600, 150, 150], 1, -1, 1),
    ]:
        signal = np.select([regions == name for name in "ABC"], rates)
        if key == "oc":
            signal[8, 9] = 0
        dark = 40 if key == "sc" else 20
        raw = signal * ms + dark
        raw[9, {"oc": 10, "sc": 11, "el": 12}[key]] = 4095
        shifted = np.nan_to_num(_shift(raw, -dy, -dx), nan=dark)
        np.save(out / f"{key}.npy", shifted.astype(np.uint16))
        row[key] = f"{key}.npy"
        meta = dict(ms=ms, dark=dark, sat=4095, dy=dy, dx=dx)
        row.update({f"{key}_{k}": str(v) for k, v in meta.items()})
    pd.DataFrame([row]).to_csv(out / "synthetic_manifest.csv", index=False)
    stats = _analyze(row, out, out, "synthetic", regions)
    summary = pd.DataFrame([{**{key: row[key] for key in KEYS}, **stats}])
    summary.to_csv(out / "synthetic_summary.csv", index=False)
    with np.load(out / "synthetic.npz") as maps:
        valid = np.isfinite(maps["quenching"]) & np.isfinite(maps["el"])
        baseline = np.median(maps["el"][valid & (regions == "A")])
        results = []
        for region in "ABC":
            use = valid & (regions == region)
            results.append(dict(region=region, pixels=int(use.sum()),
                                pl_oc_counts_ms=np.median(maps["pl_oc"][use]),
                                pl_sc_counts_ms=np.median(maps["pl_sc"][use]),
                                quenching=np.median(maps["quenching"][use]),
                                el_relative_to_A=np.median(maps["el"][use]) / baseline))
    pd.DataFrame(results).to_csv(out / "synthetic_regions.csv", index=False)
    return summary

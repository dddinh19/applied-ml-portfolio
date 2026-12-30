"""Assemble a portable dashboard. Inline only generated data and local assets."""
import base64
import json
from pathlib import Path

from .measurements import KEYS


def _image(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _records(frame):
    # Preserve missing data as null rather than the nonstandard JSON token NaN.
    return json.loads(frame.to_json(orient="records", double_precision=15))


def write_report(out, scans, traces, pairs, rejected, summary):
    columns = ["voltage_V", "j_out_mA_cm2", "j_fit_mA_cm2"]
    curves = {key: json.loads(frame[columns].to_json(orient="values", double_precision=10))
              for key, frame in traces.groupby(KEYS, sort=False)}
    records = _records(scans)
    maps = {}
    for row in records:
        row["trace"] = curves[tuple(row[k] for k in KEYS)]
        name = row.get("image_map")
        if name and name not in maps:
            maps[name] = _image(out / "images" / name)
    payload = dict(summary=summary, rows=records, pairs=_records(pairs), rejected=_records(rejected),
                   maps=maps, demo=_image(out / "image_demo" / "synthetic.png")
                   if summary["image_demo"] else None)
    assets = Path(__file__).with_name("dashboard")
    html = (assets / "index.html").read_text(encoding="utf-8")
    for name in ("styles.css", "app.js"):
        html = html.replace("{{" + name + "}}", (assets / name).read_text(encoding="utf-8"))
    data = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    (out / "SolarLab.html").write_text(html.replace("{{payload}}", data), encoding="utf-8")

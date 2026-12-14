"""Show the current implemented projects and saved experiment provenance."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parent


def main():
    print(f"Python: {sys.version.split()[0]}")
    print("Launch: ./run.sh serve | Reproduce: ./run.sh demo | Verify: ./run.sh test")
    for project in ("DiscoveryLab","IntentSearch","FeedbackLab"):
        path=ROOT/project/"outputs/demo/metrics.json"
        if path.exists():
            data=json.loads(path.read_text())
            print(f"{project}: completed run; data={data['data_kind']}")
            print(f"  Report: {path.parent/'REPORT.md'}")
        else:
            print(f"{project}: implementation ready; run ./run.sh demo to generate artifacts")


if __name__=="__main__":main()

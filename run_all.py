"""Execute the complete reproducible portfolio demo, sequentially on local CPU."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true',help='Short integration run; default is the larger experiment')
    args=parser.parse_args()
    jobs=[['-m','DiscoveryLab.main','demo','--epochs','8' if args.quick else '24'],
          ['-m','IntentSearch.main','demo','--epochs','10' if args.quick else '30'],
          ['-m','FeedbackLab.main','demo','--n','3000' if args.quick else '5000','--repeats','20' if args.quick else '50']]
    for job in jobs:
        subprocess.run([sys.executable,*job],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,check=True)
    print('\nAll three experiments completed. Run ./run.sh serve to open the local demonstration.')


if __name__=='__main__':main()

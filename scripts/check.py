"""Run the portable offline test suites."""
import subprocess, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    suites=['tests/filtering','tests/retrieval','tests/saferecover','evaluation/tests','evaluation/judge/tests','integration/tests']
    for suite in suites:
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',suite,'-q'],cwd=ROOT,check=True)
    print('All portable test suites passed.')
if __name__=='__main__':main()

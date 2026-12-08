"""Run this local module with the workspace's existing CUDA and Optuna environments."""
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(ROOT))
sys.path.extend(['/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages','/home/lockr/projects/FrankenML_AlphaFuture2026/.venv/lib/python3.12/site-packages'])
from experiments.target_039.large_signal_search.graph_tokens_full.run import main
if __name__=='__main__':main()

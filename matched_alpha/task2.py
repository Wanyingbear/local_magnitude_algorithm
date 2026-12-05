"""Run the shared ten-seed RF/GBDT experiment for Local49 and Aux37."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pipeline.train import main
from pipeline.repeated_task2 import parser


def train(workers=4, protocols=None, models=None, **options):
    return main(workers=workers, protocols=protocols, models=models, **options)


if __name__ == "__main__":
    train(**vars(parser().parse_args()))

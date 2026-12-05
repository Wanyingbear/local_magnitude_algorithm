"""Train and resume the ten-seed Task 2 study; Spyder and CLI entry point."""
from .repeated_task2 import parser, train


def main(workers=4, protocols=None, aggregate_only=False, force_retrain=False, **options):
    train(workers=workers, protocols=protocols, aggregate_only=aggregate_only,
          force_retrain=force_retrain, **options)
    if options.get("shard_count", 1) == 1:
        from .repeated_audit import audit
        return audit(allow_partial=True)


if __name__ == "__main__":
    main(**vars(parser().parse_args()))

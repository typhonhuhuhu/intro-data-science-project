import argparse
from importlib import import_module

from model_optimization.common import initialize

STAGES = {
    "audit": ("audit", ("run",)),
    "ranking": ("ranking", ("run",)),
    "queue": ("queues", ("run_engine", "analysis")),
    "long": ("long_review", ("run",)),
    "package": ("package", ("export",)),
    "verify": ("package", ("verify",)),
    "report": ("report", ("report",)),
}


def main():
    parser = argparse.ArgumentParser(description="Final historical model review and course handoff")
    parser.add_argument("stage", choices=("all", *STAGES))
    args = parser.parse_args()
    initialize()
    for stage in STAGES if args.stage == "all" else (args.stage,):
        module_name, functions = STAGES[stage]
        module = import_module(f".{module_name}", __package__)
        for function in functions:
            getattr(module, function)()
        print(stage, "complete", flush=True)


if __name__=="__main__":
    main()

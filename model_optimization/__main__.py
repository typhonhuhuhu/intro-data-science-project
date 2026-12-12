import argparse
import traceback

from .common import CHECK, OUT, event, freeze, initialize, lock, read


def main():
    parser = argparse.ArgumentParser(description="US-Accidents independent retrospective validation")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "diagnose", "resume", "evaluate", "report", "test"):
        commands.add_parser(name)
    run = commands.add_parser("run")
    run.add_argument("--task", choices=("severity", "duration", "all"), default="all")
    replay = commands.add_parser("replay")
    replay.add_argument("--task", choices=("severity", "four", "duration", "long", "quantiles"), required=True)
    replay.add_argument("ids", nargs="+", type=int)
    args = parser.parse_args()
    protocol = initialize()
    if args.command == "replay":
        import json
        from .delivery import Replay
        print(json.dumps(Replay(args.task).predict_many(args.ids), ensure_ascii=False))
        return
    with lock():
        freeze()
        from .data import audit
        if args.command in ("audit", "run", "resume", "diagnose"):
            audit(protocol)
        if args.command in ("run", "resume"):
            from .experiments import Lab
            lab = Lab(protocol)
            task = getattr(args, "task", "all")
            tasks = ("severity", "duration") if task == "all" else (task,)
            failures = []
            for name in tasks:
                try:
                    lab.run(name)
                except Exception as error:
                    event("task_exception", task=name, error=repr(error))
                    traceback.print_exc()
                    failures.append(name)
            if failures:
                raise RuntimeError(f"Incomplete tasks: {failures}")
        elif args.command == "diagnose":
            from .analysis import diagnose
            diagnose(protocol)
        elif args.command == "evaluate":
            from .analysis import evaluate
            evaluate(protocol)
        elif args.command == "report":
            from .reporting import report
            report(protocol)
        elif args.command == "test":
            from .delivery import test
            test(protocol)


if __name__ == "__main__":
    main()

"""One entry point for severity training, prediction, reports and verification."""
import argparse
import sys
from importlib import import_module

from severity import PACKAGE, source_path

EXPERIMENTS = [
    'binary','calibration','class1','conflict_probability','diagnostic12',
    'drift_audit','facilities','feature_comparison','final_holdout','followup',
    'gated_decision','geo_ablation','local_service','operational','priority123',
    'probability','protected_decision','queue_choice_audit','queue_replay',
    'region_audit','retrain','rolling','runtime','separated_evaluation',
    'simplification','source1','source_audit','source_probability','stage234',
]
TOOLS = ['build_runtime','download_catboost','resume_catboost_gpu','resume_catboost_priority','review_cards']


def main():
    from severity.delivery import configure_parser

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    run = commands.add_parser('run',help='Run an experiment or its existing prediction options')
    run.add_argument('experiment',choices=EXPERIMENTS)
    run.add_argument('arguments',nargs=argparse.REMAINDER)
    report = commands.add_parser('report',help='Rebuild a saved report')
    report.add_argument('name')
    verify = commands.add_parser('verify',help='Run a historical interface or model verification')
    verify.add_argument('name',choices=['runtime','research_b','priority123','rolling','conflict_probability'])
    commands.add_parser('test',help='Run the consolidated regression tests')
    tool = commands.add_parser('tool',help='Run a historical setup or review helper')
    tool.add_argument('name',choices=TOOLS)
    delivery = commands.add_parser('delivery', help='Frozen Source1 historical replay')
    configure_parser(delivery)
    args = parser.parse_args()
    if args.command=='run':
        path = source_path('severity_'+args.experiment+'.py')
        sys.argv = [str(path),*args.arguments]
        import_module('severity_'+args.experiment).command()
    elif args.command=='report':
        from severity import reports
        reports.run(args.name)
    elif args.command=='verify':
        from severity import tests as checks
        getattr(checks,args.name)()
    elif args.command=='tool':
        from severity import tests as checks
        getattr(checks,args.name)()
    elif args.command=='delivery':
        from severity.delivery import run_command
        run_command(args)
    else:
        import unittest
        from severity import tests as checks
        suite = unittest.defaultTestLoader.loadTestsFromModule(checks)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)


if __name__=='__main__':
    main()

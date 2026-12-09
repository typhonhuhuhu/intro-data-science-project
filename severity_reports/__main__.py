"""One command for rebuilding the saved severity analysis reports."""
import argparse
from importlib import import_module

REPORT_MODULES = {
    'stage234': 'history',
    'class1': 'history',
    'priority123': 'history',
    'rolling': 'history',
    'diagnostic12': 'history',
    'calibration': 'evaluation',
    'feature_comparison': 'evaluation',
    'separated_evaluation': 'evaluation',
    'runtime': 'evaluation',
    'source_audit': 'sources',
    'source_probability': 'sources',
    'protected_decision': 'sources',
    'queue_replay': 'queue',
    'queue_choice_audit': 'queue',
}

def main():
    parser = argparse.ArgumentParser(description="Rebuild a report from completed severity experiment outputs")
    parser.add_argument("report", choices=sorted(REPORT_MODULES))
    name = parser.parse_args().report
    module = import_module("severity_reports." + REPORT_MODULES[name])
    getattr(module, name)()

if __name__ == "__main__":
    main()

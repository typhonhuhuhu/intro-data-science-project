"""Run time, weather and sampled location analyses from one command."""
import argparse

from visualization import DEFAULT_DATA, DEFAULT_OUTPUT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('analysis',choices=['time','weather','all'],nargs='?',default='all')
    parser.add_argument('--input',default=str(DEFAULT_DATA))
    parser.add_argument('--output',default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    run(args.analysis,args.input,args.output)


if __name__=='__main__':
    main()

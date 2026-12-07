import argparse
import sys
import yaml

from muvis_align.Pipeline import Pipeline


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='muvis-align: register and fuse a project')
    parser.add_argument('project', help='The project file, as the napari plugin saves it')
    parser.add_argument('--verbose', action='store_true', help="Show muvis-align's own logging on the console")
    parser.add_argument('--debug', action='store_true', help='Log external libraries at debug level')

    args = parser.parse_args()
    print(f'Project file: {args.project}')
    with open(args.project, 'r', encoding='utf8') as file:
        params = yaml.safe_load(file)

    pipeline = Pipeline(params, verbose=args.verbose, debug=args.debug)
    # a job or script sees a failed run as one
    sys.exit(0 if pipeline.run() else 1)

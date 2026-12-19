"""Command line entry point: facade-windows <command>."""
import argparse

from . import evaluate, frames, inspect_labels, prepare, report

COMMANDS = {
    "inspect": inspect_labels,
    "prepare": prepare,
    "frames": frames,
    "evaluate": evaluate,
    "report": report,
}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="facade-windows", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, module in COMMANDS.items():
        summary = module.__doc__.strip().splitlines()[0]
        sub = subparsers.add_parser(name, help=summary, description=summary)
        module.add_arguments(sub)
        sub.set_defaults(run=module.run)
    args = parser.parse_args(argv)
    args.run(args)

"""
VIEWER: interactive explorer of NESTOR results (Streamlit).

  PYRAMID VIEWER --export --battery battery.tsv -o bundle/     # build the bundle from NESTOR outputs
  PYRAMID VIEWER --export -i <NESTOR folder> --task NAME -o bundle/
  PYRAMID VIEWER --export --battery battery.tsv --add NAME=<NESTOR_SURV folder> \
                 --clinical-run NAME=<NESTOR_SURV folder with --clinical> -o bundle/   # + a survival task
  PYRAMID VIEWER -i bundle/                                    # open the explorer in the browser

The export needs only the core PYRAMID dependencies; the explorer needs the optional extra
(pip install -e ".[viewer]").
"""

import os
import subprocess
import sys

import pandas as pd

from ..utils import log, error


def run(parser, args):

	if args.export:

		from . import export
		if args.battery:
			b = pd.read_csv(args.battery, sep='\t')
			if not {'task', 'outdir'} <= set(b.columns):
				error(f'{args.battery} must have the columns task and outdir')
				sys.exit(1)
			tasks = list(zip(b['task'].astype(str), b['outdir'].astype(str)))
			for item in args.override or []:
				k, _, v = item.partition('=')
				tasks = [(t, v if t == k else d) for t, d in tasks]
		elif args.input and len(args.input) == 1 and args.task:
			tasks = [(args.task, args.input[0])]
		elif args.add:
			tasks = []
		else:
			error('--export needs --battery, or -i <one NESTOR folder> with --task, or --add TASK=DIR')
			sys.exit(1)
		bad = [x for x in (args.add or []) + (args.clinical_run or []) if '=' not in x]
		if bad:
			error(f'--add and --clinical-run expect TASK=DIR, got {", ".join(bad)}')
			sys.exit(1)
		tasks += [tuple(x.split('=', 1)) for x in args.add or []]
		if len({t for t, _ in tasks}) < len(tasks):
			error('the same task name is given twice')
			sys.exit(1)
		clinical = dict(x.split('=', 1) for x in args.clinical_run or [])
		if not args.output:
			error('--export needs -o/--output (bundle folder)')
			sys.exit(1)
		try:
			export.run({'tasks': tasks, 'out': args.output, 'json': args.json, 'clinical': clinical, 'tau': args.tau})
		except (FileNotFoundError, FileExistsError, ValueError) as e:
			error(str(e))
			sys.exit(1)
		return

	if not args.input or len(args.input) != 1 or not os.path.exists(os.path.join(args.input[0], 'manifest.json')):
		error('-i must be a bundle folder written by PYRAMID VIEWER --export (it contains manifest.json)')
		sys.exit(1)
	try:
		import streamlit  # noqa: F401
	except ImportError:
		error('the explorer needs Streamlit: pip install -e ".[viewer]"')
		sys.exit(1)
	app = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')
	log(f'Opening the explorer on http://localhost:{args.port} (Ctrl-C to stop)')
	subprocess.run([sys.executable, '-m', 'streamlit', 'run', app, '--server.port', str(args.port),
					'--server.headless', 'true', '--browser.gatherUsageStats', 'false', '--client.toolbarMode', 'minimal',
					'--', '--bundle', os.path.abspath(args.input[0])])

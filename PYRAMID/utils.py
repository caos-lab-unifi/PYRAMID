from argparse import HelpFormatter
from datetime import datetime
import warnings as _warnings_module


def log(msg):

	'''
	Logs a standard progress message with a timestamp.
	'''

	now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
	print(f"[{now}][Message] {msg}")


def warn(msg):

	'''
	Logs a warning message with a timestamp when a non-critical issue occurs.
	'''

	now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
	print(f"[{now}][Warning] {msg}")


def error(msg):

	'''
	Logs an error message with a timestamp, intended for use before a script exit.
	'''

	now = datetime.now().strftime('%d/%m/%Y %H:%M:%S')
	print(f"[{now}][Error] {msg}")


def redirect_python_warnings():

	'''
	Route Python's own warnings.warn() (used internally by scikit-learn/imbalanced-learn,
	e.g. ConvergenceWarning) through the same [date][Warning] format as PYRAMID's own
	warn(), instead of the raw "path/to/file.py:123: SomeWarning: message\\n  warnings.warn(...)"
	text Python prints by default. Call this once, when --verbose is set (when warnings
	aren't suppressed entirely) so the log stays consistently formatted end to end.
	'''

	def _formatted_showwarning(message, category, filename, lineno, file=None, line=None):

		warn(f'{category.__name__}: {message}')

	_warnings_module.showwarning = _formatted_showwarning


def mergeDFs(df1, df2):

	'''
	Inner-join two DataFrames on their indices and return the merged result.

	Parameters
	----------
	df1 : pd.DataFrame
	df2 : pd.DataFrame
	'''

	df_final = df1.merge(df2, left_index=True, right_index=True)

	return df_final


class CustomFormat(HelpFormatter):

	'''
	Custom help format
	'''

	def _format_action_invocation(self, action):

		if not action.option_strings:

			default = self._get_default_metavar_for_positional(action)
			metavar, = self._metavar_formatter(action, default)(1)

			return metavar

		else:

			parts = []

			if action.nargs == 0:

				parts.extend(action.option_strings)

			else:

				default = self._get_default_metavar_for_optional(action)
				args_string = self._format_args(action, default)

				for option_string in action.option_strings:

					parts.append(option_string)

				return '%s %s' % (', '.join(parts), args_string)

			return ', '.join(parts)

	def _get_default_metavar_for_optional(self, action):

		return action.dest.upper()

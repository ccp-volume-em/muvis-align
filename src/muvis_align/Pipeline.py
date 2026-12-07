import logging
from threading import Thread
from tqdm import tqdm

from muvis_align.MVSRegistration import MVSRegistration, check_operation_layout
from muvis_align.logging import init_logging


class Pipeline(Thread):
    def __init__(self, params):
        super().__init__()
        self.params = params

        self.params_general = params['general']
        params_logging = self.params_general.get('logging', {})
        log_filename = params_logging.get('filename', 'log/muvis-align.log')
        log_format = params_logging.get('format', '%(asctime)s %(levelname)s: %(message)s')
        self.verbose = params_logging.get('verbose', False)
        self.debug = params_logging.get('debug', False)
        init_logging(log_filename, log_format, verbose=self.verbose, debug=self.debug)

    def run(self):
        """Run every operation; True if none raised an error (an operation skipped on purpose is no error)."""
        break_on_error = self.params_general.get('break_on_error', False)
        errors = 0
        for operation_params in tqdm(self.params['operations']):
            error = False
            input_path = operation_params.get('input_output', {}).get('input_path')
            logging.info(f'Input: {input_path}')
            try:
                self.run_operation(operation_params)
            except Exception as e:
                logging.exception(f'Error processing: {input_path}')
                print(f'Error processing: {input_path}: {e}')
                error = True
                errors += 1

            if error and break_on_error:
                break

        if errors:
            logging.error(f'Done: {errors} of {len(self.params["operations"])} operations failed')
        else:
            logging.info('Done!')
        return errors == 0

    def run_operation(self, params):
        check_operation_layout(params)
        mvs_registration = MVSRegistration()
        if not mvs_registration.init_params(params_general=self.params_general, params=params):
            logging.warning(f'Skipping: no files in {params.get("input_output", {}).get("input_path")}')
            return False
        return mvs_registration.run()

import logging

from muvis_align.MVSRegistration import MVSRegistration, check_project_layout
from muvis_align.file.project_yaml import get_template_params, update_params
from muvis_align.file.resources import get_project_template
from muvis_align.logging import init_logging
from muvis_align.ui.bilayers_util import get_section_dict


class Pipeline:
    """Runs a project file's registration and fusion from the command line, as the plugin would."""
    def __init__(self, params, verbose=False, debug=False):
        check_project_layout(params)
        template = get_section_dict(get_project_template(), ['inputs', 'parameters', 'display_only', 'outputs'])
        # unset settings take the template's defaults, as the plugin gives them
        self.params = update_params(get_template_params(template), params)
        self.verbose = verbose
        self.debug = debug
        init_logging(verbose=verbose, debug=debug)

    def run(self):
        """Run the project; True if it raised no error (a project skipped for having no files is no error)."""
        input_path = self.params.get('input_output', {}).get('input_path')
        logging.info(f'Input: {input_path}')
        try:
            mvs_registration = MVSRegistration()
            if mvs_registration.init_params(self.params, verbose=self.verbose, debug=self.debug):
                mvs_registration.run()
            else:
                logging.warning(f'Skipping: no files in {input_path}')
        except Exception as error:
            logging.exception(f'Error processing: {input_path}')
            print(f'Error processing: {input_path}: {error}')
            return False
        logging.info('Done!')
        return True

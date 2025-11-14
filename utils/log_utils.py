from utils.file_utils import FileUtils


class LoggerUtils:
    def __init__(self, logger_filepath):
        self._logger_filepath = logger_filepath
        self._logger_data = {}

    def add_field_value(self, field_name, field_value):
        self._logger_data[field_name] = field_value

    def add_field_values_list(self, field_name, field_values_list):
        if field_name not in self._logger_data:
            self._logger_data[field_name] = []

        self._logger_data[field_name].extend(field_values_list)

    def log(self):
        FileUtils.create_file(self._logger_filepath)
        FileUtils.write_dict_to_file(self._logger_filepath, self._logger_data)

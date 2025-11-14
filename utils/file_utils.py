import csv
import json
import multiprocessing
import numpy as np
import os
import re
import shutil
import torch

from scipy.io import loadmat

from utils.msg_utils import Msg


class FileUtils:
    @staticmethod
    def create_dir(dir_path, do_force_create=False):
        if os.path.isdir(dir_path):
            if do_force_create:
                shutil.rmtree(dir_path)
                os.makedirs(dir_path)
            return

        os.makedirs(dir_path)

    @staticmethod
    def create_file(out_filepath):
        FileUtils.create_dir(os.path.dirname(out_filepath))
        file = open(out_filepath, 'wb')
        file.close()

    @staticmethod
    def delete_file(filepath):
        if os.path.isfile(filepath):
            os.remove(filepath)

    @staticmethod
    def copy_file(src_filepath, dest_filepath):
        shutil.copy2(src_filepath, dest_filepath)

    @staticmethod
    def get_rel_filepath(dirpath, filepath):
        return os.path.relpath(filepath, dirpath)

    @staticmethod
    def write_to_file(out_filepath, file_contents):
        if not os.path.isfile(out_filepath):
            FileUtils.create_file(out_filepath)

        with open(out_filepath, "w") as file:
            file.write(file_contents)

    @staticmethod
    def write_row_to_file(out_filepath, row_data):
        """
        Writes a new row into the given file
        :param out_filepath: name of the file that is to be written in
        :param row_data: the entire row entry that is to be written into the file
        :return: None
        """
        if not os.path.isfile(out_filepath):
            FileUtils.create_file(out_filepath)

        try:
            file = open(out_filepath, 'a')
            writer = csv.writer(file)
            writer.writerow(row_data)
            file.close()

        except Exception as e:
            Msg.print_error("ERROR [write_row_to_file]: could not write into " + out_filepath)
            Msg.print_error(str(e))
            assert False

    @staticmethod
    def write_list_to_file(out_filepath, file_contents_as_list):
        if "npy" in FileUtils.get_file_basename(out_filepath)[1]:
            np.save(out_filepath, file_contents_as_list)
            return

        with open(out_filepath, "w") as file:
            for line in file_contents_as_list:
                file.write(line)

    @staticmethod
    def write_dict_to_file(out_filepath, file_contents_as_dict):
        if "npy" in FileUtils.get_file_basename(out_filepath)[1]:
            np.save(out_filepath, file_contents_as_dict)
            return

        if "pt" in FileUtils.get_file_basename(out_filepath)[1]:
            torch.save(file_contents_as_dict, out_filepath)
            return

        json.dump(file_contents_as_dict, open(out_filepath, 'w'), indent=4)

    @staticmethod
    def read_csv_file(filepath, delimiter=","):
        """
        Reads and returns the data within the given file,
        or returns with an error message if no such file exists
        :param filepath    : name of the file that is to be read
        :param delimiter    : the type of the delimiter
        :return: a list of list containing all the data
        """

        try:
            file = open(filepath, 'r')
            reader = csv.reader(file, delimiter=delimiter)

            data = []
            for row in reader:
                data.append(row)
            file.close()

            return data

        except Exception:
            Msg.print_error("Error while reading from " + filepath)
            raise FileNotFoundError

    @staticmethod
    def read_json_file(filepath):
        try:
            return json.load(open(filepath, 'r'))

        except Exception:
            Msg.print_error("Error while reading from " + filepath)
            raise FileNotFoundError

    @staticmethod
    def read_mat_file(filepath):
        try:
            return loadmat(filepath)

        except Exception:
            Msg.print_error("Error while reading from " + filepath)
            raise FileNotFoundError

    @staticmethod
    def read_npy_file(filepath):
        try:
            return np.load(filepath, allow_pickle=True)

        except Exception:
            Msg.print_error("Error while reading from " + filepath)
            raise FileNotFoundError

    @staticmethod
    def read_pt_file(filepath):
        try:
            return torch.load(filepath)

        except Exception:
            Msg.print_error("Error while reading from " + filepath)
            raise FileNotFoundError

    @staticmethod
    def check_is_file(filepath):
        return os.path.isfile(filepath)

    @staticmethod
    def check_is_dir(dir_path):
        return os.path.isdir(dir_path)

    @staticmethod
    def get_dir_list_in_directory(dir_path):
        try:
            return list(filter(os.path.isdir, [os.path.join(dir_path, i) for i in os.listdir(dir_path)]))
        except Exception as e:
            Msg.print_error("ERROR: issue in retrieving directory list within given directory " + dir_path)
            Msg.print_error(str(e))

    @staticmethod
    def get_files_in_directory(dir_path, is_sorted=True, is_recursive=False):
        try:
            file_paths_list = list(filter(
                os.path.isfile, [os.path.join(dir_path, i) for i in os.listdir(dir_path) if not i.startswith('.')])
            )

            if is_recursive:
                for subdir in FileUtils.get_dir_list_in_directory(dir_path):
                    file_paths_list.extend(FileUtils.get_files_in_directory(subdir, is_sorted, True))

            if not is_sorted:
                return file_paths_list
            return sorted(file_paths_list, key=lambda f: [int(n) for n in re.findall(r"\d+", f)])
        except Exception as e:
            Msg.print_error("ERROR: issue in retrieving files within directory " + dir_path)
            Msg.print_error(str(e))

    @staticmethod
    def get_file_basename(filepath, is_attached=False):
        if is_attached:
            return os.path.basename(filepath)
        return os.path.splitext(os.path.basename(filepath))

    @staticmethod
    def copy_dir(src_dirpath, dst_dirpath):
        src_file_paths_list = FileUtils.get_files_in_directory(src_dirpath, is_recursive=True)

        dst_file_paths_list = []
        for src_file_path in src_file_paths_list:
            rel_path = FileUtils.get_rel_filepath(src_dirpath, src_file_path)

            sub_dir_names = rel_path.split("/")[:-1]
            if len(sub_dir_names) > 0:
                dst_sub_dirpath = os.path.join(dst_dirpath, *sub_dir_names)
                FileUtils.create_dir(dst_sub_dirpath)

            dst_file_paths_list.append(os.path.join(dst_dirpath, rel_path))

        cores = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cores)
        pool.starmap(FileUtils.copy_file, zip(src_file_paths_list, dst_file_paths_list))
        pool.close()
        pool.join()

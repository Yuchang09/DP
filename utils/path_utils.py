import os


class PathUtils:
    SLASH = "/"
    UNDERSCORE = "_"

    @staticmethod
    def join(*path_elements_list):
        if isinstance(path_elements_list, (list, tuple)) and len(path_elements_list) == 1:
            return path_elements_list[0]
        return os.path.join(path_elements_list[0], *path_elements_list[1:])

    @staticmethod
    def get_root_dir_path():
        return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    @staticmethod
    def get_library_dir_path():
        return os.path.join(PathUtils.get_root_dir_path(), "library")

    @staticmethod
    def get_out_dir_path():
        return os.path.join(PathUtils.get_root_dir_path(), "out")

    @staticmethod
    def get_lib_wustl_dir_path():
        return os.path.join(PathUtils.get_library_dir_path(), "wustl")

    @staticmethod
    def get_wustl_dataset_dirpath(img_dataset_type='imagenet'):
        return PathUtils.join(PathUtils.get_lib_wustl_dir_path(), img_dataset_type + "500")

    @staticmethod
    def get_misha_dataset_dirpath(img_dataset_type='imagenet'):
        return "/gpfs/radev/scratch/yildirim/shared_datasets/" + img_dataset_type + "/train"

    @staticmethod
    def get_milgram_dataset_dirpath(img_dataset_type='imagenet'):
        return "/gpfs/milgram/pi/yildirim/shared_datasets/" + img_dataset_type + "/train"

    @staticmethod
    def get_lib_network_weights_dir_path():
        return os.path.join(PathUtils.get_library_dir_path(), "network_weights")

    @staticmethod
    def get_out_train():
        return PathUtils.join(PathUtils.get_out_dir_path(), "train")

    @staticmethod
    def get_out_eval():
        return os.path.join(PathUtils.get_out_dir_path(), "eval")

    @staticmethod
    def get_out_reg_results():
        return os.path.join(PathUtils.get_out_dir_path(), "reg_results")

    @staticmethod
    def get_out_eval_imagenet():
        return PathUtils.join(PathUtils.get_out_eval(), "imagenet")

    @staticmethod
    def get_out_eval_coco():
        return PathUtils.join(PathUtils.get_out_eval(), "coco")

    @staticmethod
    def get_out_eval_isola():
        return PathUtils.join(PathUtils.get_out_eval(), "isola")

    @staticmethod
    def get_analysis_out_dir_path():
        return os.path.join(PathUtils.get_root_dir_path(), "analysis_out")

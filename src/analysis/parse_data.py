import numpy as np

from utils.config_utils import DOPTrainConfig
from utils.file_utils import FileUtils
from utils.path_utils import PathUtils
from src.modules.dop_module import DOPModelOutput


class ModelFileData:
    def __init__(self, img_filepath, svm_score, dist_nt, dist_t1, dist_t5, mse_recon_error, aux_spec_error, iter_num):
        self._img_filepath = img_filepath

        self._svm_score = svm_score
        self._dist_network = dist_nt
        self._dist_imagenet_top1 = dist_t1
        self._dist_imagenet_top5 = dist_t5
        self._mse_recon_error = mse_recon_error
        self._aux_spec_error = aux_spec_error
        self._iter_num = iter_num

    def get_svm_score(self):
        return self._svm_score

    def get_dist_network(self):
        return self._dist_network

    def get_dist_imagenet_top1(self):
        return self._dist_imagenet_top1

    def get_dist_imagenet_top5(self):
        return self._dist_imagenet_top5

    def get_mse_recon_error(self):
        return self._mse_recon_error

    def get_aux_spec_error(self):
        return self._aux_spec_error

    def get_iter_num(self):
        return self._iter_num

    def get_img_filepath(self):
        return self._img_filepath


class ModelData:
    def __init__(self, dataset_name, model_name, layer_number, epoch_num, run_num):
        self._dataset_name = dataset_name
        self._model_name = model_name
        self._layer_number = layer_number
        self._epoch_num = epoch_num
        self._run_num = run_num

        self.model_out_data_dict = {}

    def add_model_out_data(self, img_name, model_out_data):
        self.model_out_data_dict[img_name] = model_out_data

    def get_model_name(self):
        return self._model_name

    def get_dataset_name(self):
        return self._dataset_name

    def get_layer_number(self):
        return self._layer_number

    def get_run_num(self):
        return self._run_num

    def get_epoch_num(self):
        return self._epoch_num

    def get_img_name_list(self):
        return list(self.model_out_data_dict.keys())

    def get_model_data_value(self, img_name, model_metric):
        model_out_data = self.model_out_data_dict[img_name]
        if model_metric == DOPModelOutput.SVM_SCORE:
            return model_out_data.get_svm_score()
        elif model_metric == DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE:
            return model_out_data.get_dist_network()
        elif model_metric == DOPModelOutput.DISTINCTIVENESS_TOP1:
            return model_out_data.get_dist_imagenet_top1()
        elif model_metric == DOPModelOutput.DISTINCTIVENESS_TOP5:
            return model_out_data.get_dist_imagenet_top5()
        elif model_metric == DOPModelOutput.BATCH_MSE_RECON_ERROR:
            return model_out_data.get_mse_recon_error()
        elif model_metric == DOPModelOutput.BATCH_AUX_SPEC_ERROR:
            return model_out_data.get_aux_spec_error()
        elif model_metric == DOPModelOutput.ITER_NUM:
            return model_out_data.get_iter_num()
        elif model_metric == DOPModelOutput.NUM_ACTIVATED:
            return model_out_data.get_num_activated()
        elif model_metric == DOPModelOutput.IMG_FILEPATH:
            return model_out_data.get_img_filepath()
        return None


class Parser:
    MODEL_BY_EPOCH_LAYER = "MODEL_BY_EPOCH_LAYER"

    @staticmethod
    def _get_base_dirpath(model_dirname, dataset_name, model_name, layer_num, epoch_num):
        s_dirname = "dop_eval_" + str(epoch_num)
        s_s_dirname = model_name + "_layer_" + str(layer_num)
        return PathUtils.join(PathUtils.get_out_dir_path(), model_dirname, s_dirname, dataset_name, s_s_dirname)

    @staticmethod
    def _get_results_npy_data(npy_filepath):
        return FileUtils.read_npy_file(npy_filepath).item()[0]

    @staticmethod
    def _get_distinctiveness_csv_data(backbone_name, csv_filepath):
        return_data = {}

        csv_data = FileUtils.read_csv_file(csv_filepath)[1:]
        for row in csv_data:
            if row[0] != backbone_name:
                continue

            layer_num = row[1]
            filepath = row[2]
            distinctiveness_score = float(row[3])
            if layer_num not in return_data:
                return_data[layer_num] = {}
            return_data[layer_num][filepath] = distinctiveness_score

        return return_data

    @staticmethod
    def _add_npy_data(backbone_name, model_data, data_dirpath, layer_num):
        npy_filepath = PathUtils.join(data_dirpath, DOPTrainConfig.OUT_DOP_RESULTS_FILENAME)
        svm_filepath = PathUtils.join(data_dirpath, DOPTrainConfig.OUT_SVM_FILENAME)
        dist_t1_filepath = PathUtils.join(PathUtils.get_lib_wustl_dir_path(), "wustl_distinctiveness_t1.csv")
        dist_t5_filepath = PathUtils.join(PathUtils.get_lib_wustl_dir_path(), "wustl_distinctiveness_t5.csv")

        npy_data = Parser._get_results_npy_data(npy_filepath)
        svm_data = FileUtils.read_csv_file(svm_filepath)[0]
        dist_t1_data = Parser._get_distinctiveness_csv_data(backbone_name, dist_t1_filepath)
        dist_t5_data = Parser._get_distinctiveness_csv_data(backbone_name, dist_t5_filepath)

        for row in npy_data:
            img_filepath = row[DOPModelOutput.IMG_FILEPATH][0]
            img_filename = img_filepath.split("/")[-1].lower()

            svm_score = float(svm_data[-1])

            d_nt = row[DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE]
            d_t1 = dist_t1_data[layer_num][img_filepath]
            d_t5 = dist_t5_data[layer_num][img_filepath]

            mse_recon_error = row[DOPModelOutput.BATCH_MSE_RECON_ERROR]
            if DOPModelOutput.BATCH_AUX_SPEC_ERROR in row:
                aux_spec_error = row[DOPModelOutput.BATCH_AUX_SPEC_ERROR]
            else:
                aux_spec_error = row[DOPModelOutput.BATCH_MEAN_RECON_ERROR]

            i_num = None
            if DOPModelOutput.ITER_NUM in row:
                i_num = row[DOPModelOutput.ITER_NUM]

            out_data = ModelFileData(img_filepath, svm_score, d_nt, d_t1, d_t5, mse_recon_error, aux_spec_error, i_num)
            model_data.add_model_out_data(img_filename, out_data)

    @staticmethod
    def _parse_model_file_data(model_name, dataset_name, backbone_name):
        model_data_by_l_e_r = {}

        out_filepath = PathUtils.get_out_eval_imagenet()
        root_data_dirpath = PathUtils.join(out_filepath, model_name)

        backbone_layer_num_paths_list = FileUtils.get_dir_list_in_directory(root_data_dirpath)
        for backbone_layer_num_path in backbone_layer_num_paths_list:
            backbone_layer_num = FileUtils.get_file_basename(backbone_layer_num_path, True)
            backbone = backbone_layer_num.split("_")[0]
            if backbone != backbone_name:
                continue

            layer_num = backbone_layer_num.split("_")[-1]
            model_data_by_l_e_r[layer_num] = {}

            epoch_dirpath = PathUtils.join(root_data_dirpath, backbone_layer_num)
            epoch_list = FileUtils.get_dir_list_in_directory(epoch_dirpath)
            for epoch in epoch_list:
                epoch_num = epoch.split("_")[-1]
                model_data_by_l_e_r[layer_num][epoch_num] = {}

                run_dirpath = PathUtils.join(epoch_dirpath, epoch)
                run_list = FileUtils.get_dir_list_in_directory(run_dirpath)
                for run in run_list:
                    run_num = run.split("_")[-1]
                    model_data = ModelData(dataset_name, model_name, layer_num, epoch_num, run_num)
                    Parser._add_npy_data(backbone_name, model_data, PathUtils.join(run_dirpath, run), layer_num)
                    model_data_by_l_e_r[layer_num][epoch_num][run_num] = model_data

        return model_data_by_l_e_r
    
    @staticmethod
    def _reformat_model_file_data(model_file_data_dict, model_metric_list):
        """
            returns: epoch_num -> model_metric -> img_name -> [list of model out values]
        """
        
        model_out_data_dict = {}
        for layer_num, epoch_dict in model_file_data_dict.items():
            model_out_data_dict[layer_num] = {}
            for epoch_num, runs_dict in epoch_dict.items():
                model_out_data_dict[layer_num][epoch_num] = {}
                for run_num, model_data in runs_dict.items():
                    model_out_data_dict[layer_num][epoch_num][run_num] = {}
                    img_name_list = model_data.get_img_name_list()
                    for img_name in img_name_list:
                        model_out_data_dict[layer_num][epoch_num][run_num][img_name] = {}
                        for metric in model_metric_list:
                            m_out = model_data.get_model_data_value(img_name, metric)
                            if np.isinf(m_out) or np.isnan(m_out):
                                m_out = np.float64(0.0)
                            model_out_data_dict[layer_num][epoch_num][run_num][img_name][metric] = m_out

        return model_out_data_dict

    @staticmethod
    def get_model_data(aux_model, dataset_name, backbone_name, model_metric_list):
        m_file_data_dict = Parser._parse_model_file_data(aux_model, dataset_name, backbone_name)
        reformatted_dict = Parser._reformat_model_file_data(m_file_data_dict, model_metric_list)
        return {aux_model: reformatted_dict}

import torch

from lightning import Trainer
from lightning.pytorch.loggers import TensorBoardLogger

from src.modules.imagenet_module import ImagenetDataModule
from src.modules.dop_module import DOPOlshausenModule, DOPSparseAutoencoderModule, DOPAutoencoderModule, \
    DOPTopKAutoencoderModule, DOPVarAutoencoderModule
from src.train.trainer import BaseTrainer
from utils.config_utils import DOPTrainConfig, AUXTrainConfig, AUXModelType, DOPTrainDatasetType
from utils.file_utils import FileUtils
from utils.path_utils import PathUtils


class DOPTrainer(BaseTrainer):
    def __init__(self, layer_number, run_sampler, num_workers):
        BaseTrainer.__init__(self)

        self._layer_number = layer_number
        self._run_sampler = run_sampler

        self._num_workers = num_workers

        self._data_module = None
        self._dop_module = None

    def _setup_dop(self, dop_norm_const, model):
        dataset_sampler = self.dataset_sampler if self._run_sampler else self.empty_sampler
        if AUXTrainConfig.DATASET_TYPE == DOPTrainDatasetType.IMAGENET:
            self._data_module = ImagenetDataModule(train_dirpath=self._train_dirpath,
                                                   val_dirpath=self._val_dirpath,
                                                   train_batch_size=self._train_batch_size,
                                                   val_batch_size=self._val_batch_size,
                                                   dataset_sampler=dataset_sampler,
                                                   num_workers=self._num_workers)

        if model == AUXModelType.OLSHAUSEN:
            self._dop_module = DOPOlshausenModule(backbone_type=DOPTrainConfig.BACKBONE,
                                                  backbone_pretrained_path=DOPTrainConfig.BACKBONE_WEIGHTS_PATH,
                                                  layer_number=self._layer_number,
                                                  dop_norm_const=dop_norm_const,
                                                  dop_batch_size=self._train_batch_size,
                                                  dop_inputs_len=DOPTrainConfig.DOP_INPUTS_LEN,
                                                  aux_neurons_len=AUXTrainConfig.NEURONS_LEN,
                                                  aux_basis_lr=AUXTrainConfig.BASIS_LR,
                                                  aux_neurons_lr=AUXTrainConfig.NEURONS_LR,
                                                  aux_lambda=AUXTrainConfig.LAMBDA,
                                                  aux_tolerance=AUXTrainConfig.TOLERANCE,
                                                  aux_iters_max=AUXTrainConfig.ITER_MAX)
        elif model == AUXModelType.SP_AE:
            self._dop_module = DOPSparseAutoencoderModule(backbone_type=DOPTrainConfig.BACKBONE,
                                                          backbone_pretrained_path=DOPTrainConfig.BACKBONE_WEIGHTS_PATH,
                                                          layer_number=self._layer_number,
                                                          dop_norm_const=dop_norm_const,
                                                          dop_inputs_len=DOPTrainConfig.DOP_INPUTS_LEN,
                                                          dop_batch_size=self._train_batch_size,
                                                          aux_neurons_len=AUXTrainConfig.NEURONS_LEN,
                                                          aux_lambda=AUXTrainConfig.LAMBDA,
                                                          aux_neurons_lr=AUXTrainConfig.NEURONS_LR)
        elif model == AUXModelType.TK_AE:
            self._dop_module = DOPTopKAutoencoderModule(backbone_type=DOPTrainConfig.BACKBONE,
                                                        backbone_pretrained_path=DOPTrainConfig.BACKBONE_WEIGHTS_PATH,
                                                        layer_number=self._layer_number,
                                                        dop_norm_const=dop_norm_const,
                                                        dop_inputs_len=DOPTrainConfig.DOP_INPUTS_LEN,
                                                        dop_batch_size=self._train_batch_size,
                                                        aux_neurons_len=AUXTrainConfig.NEURONS_LEN,
                                                        aux_lambda=AUXTrainConfig.LAMBDA,
                                                        aux_batch_tk=AUXTrainConfig.BATCH_TOP_K,
                                                        aux_neurons_lr=AUXTrainConfig.NEURONS_LR)
        elif model == AUXModelType.VAE:
            self._dop_module = DOPVarAutoencoderModule(backbone_type=DOPTrainConfig.BACKBONE,
                                                       backbone_pretrained_path=DOPTrainConfig.BACKBONE_WEIGHTS_PATH,
                                                       layer_number=self._layer_number,
                                                       dop_norm_const=dop_norm_const,
                                                       dop_inputs_len=DOPTrainConfig.DOP_INPUTS_LEN,
                                                       dop_batch_size=self._train_batch_size,
                                                       aux_neurons_len=AUXTrainConfig.NEURONS_LEN,
                                                       aux_lambda=AUXTrainConfig.LAMBDA,
                                                       aux_neurons_lr=AUXTrainConfig.NEURONS_LR)
        elif model == AUXModelType.AE:
            self._dop_module = DOPAutoencoderModule(backbone_type=DOPTrainConfig.BACKBONE,
                                                    backbone_pretrained_path=DOPTrainConfig.BACKBONE_WEIGHTS_PATH,
                                                    layer_number=self._layer_number,
                                                    dop_norm_const=dop_norm_const,
                                                    dop_inputs_len=DOPTrainConfig.DOP_INPUTS_LEN,
                                                    dop_batch_size=self._train_batch_size,
                                                    aux_neurons_len=AUXTrainConfig.NEURONS_LEN,
                                                    aux_lambda=AUXTrainConfig.LAMBDA,
                                                    aux_neurons_lr=AUXTrainConfig.NEURONS_LR)

    def _get_sub_dirname(self, r_num, e_num=None):
        outer_dirname = AUXTrainConfig.MODEL + "_" + str(AUXTrainConfig.NEURONS_LEN)
        inner_dirname = DOPTrainConfig.BACKBONE + "_" + str(self._layer_number)
        if e_num:
            epoch_dirname = "epoch_" + str(e_num)
            run_dirname = "run_" + str(r_num)
            return PathUtils.join(outer_dirname, inner_dirname, epoch_dirname, run_dirname)
        else:
            innermost_dirname = "run_" + str(r_num)
            return PathUtils.join(outer_dirname, inner_dirname, innermost_dirname)

    def _log_results(self, root_dirpath):
        dop_results_dict = self._dop_module.get_dop_results_dict()
        dop_params_dict = self._dop_module.get_dop_params_dict()

        if self._dop_module.is_svm_mode():
            out_log_filepath = PathUtils.join(root_dirpath, DOPTrainConfig.OUT_SVM_FILENAME)
            FileUtils.create_file(out_log_filepath)
            m_num = root_dirpath.split("/")[-4]
            e_num = root_dirpath.split("/")[-2]
            r_num = root_dirpath.split("/")[-1]
            FileUtils.write_row_to_file(out_log_filepath, [m_num, e_num, r_num, self._dop_module.get_svm_score()])
            return

        results_dict = {}
        for key, value in dop_results_dict.items():
            if torch.is_tensor(value):
                results_dict[key] = value.detach().cpu().numpy()
            else:
                results_dict[key] = value

        out_log_filepath = PathUtils.join(root_dirpath, DOPTrainConfig.OUT_DOP_RESULTS_FILENAME)
        FileUtils.write_dict_to_file(out_log_filepath, results_dict)

        out_log_filepath = PathUtils.join(root_dirpath, DOPTrainConfig.OUT_DOP_PARAMS_FILENAME)
        FileUtils.write_dict_to_file(out_log_filepath, dop_params_dict)

    def train(self, r_num):
        self._setup_dop(DOPTrainConfig.NORM_CONST_BY_LAYER[str(self._layer_number)], AUXTrainConfig.MODEL)

        root_dirpath = PathUtils.join(PathUtils.get_out_train(), self._get_sub_dirname(r_num))
        FileUtils.create_dir(root_dirpath)

        logger = TensorBoardLogger(save_dir=PathUtils.get_out_dir_path(), version=self._get_sub_dirname(r_num))
        trainer = Trainer(max_epochs=DOPTrainConfig.TOTAL_EPOCHS,
                          log_every_n_steps=DOPTrainConfig.LOG_FREQ,
                          check_val_every_n_epoch=10,
                          logger=logger,
                          enable_checkpointing=False,
                          reload_dataloaders_every_n_epochs=DOPTrainConfig.DATA_LOADER_RELOAD_FREQ)
        trainer.fit(self._dop_module, self._data_module)

        self._log_results(root_dirpath)

    def _eval(self, eval_root_dirpath, r_num, e_num):
        train_root_dirpath = PathUtils.join(PathUtils.get_out_train(), self._get_sub_dirname(r_num))

        dop_params_filepath = PathUtils.join(train_root_dirpath, DOPTrainConfig.OUT_DOP_PARAMS_FILENAME)
        dop_params_by_epoch_num_dict = FileUtils.read_pt_file(dop_params_filepath)
        self._dop_module.load_aux_params_from_dict(dop_params_by_epoch_num_dict[e_num])

        trainer = Trainer(max_epochs=1, logger=False, enable_checkpointing=False)
        trainer.test(self._dop_module, self._data_module)

        self._log_results(eval_root_dirpath)

    def eval_imagenet(self, r_num, e_num):
        self.set_train_dirpath(DOPTrainConfig.EVAL_IMAGENET_DATASET_DIRPATH)
        self.set_val_dirpath(None)
        self.set_train_batch_size(1)
        self._setup_dop(DOPTrainConfig.TEST_IMAGENET_NORM_CONST_BY_LAYER[str(self._layer_number)], AUXTrainConfig.MODEL)


        eval_dirpath = PathUtils.join(PathUtils.get_out_eval_imagenet(), self._get_sub_dirname(r_num, e_num))
        FileUtils.create_dir(eval_dirpath)
        self._eval(eval_dirpath, r_num, e_num)

    def eval_coco(self, r_num, e_num):
        self.set_train_dirpath(DOPTrainConfig.EVAL_COCO_DATASET_DIRPATH)
        self.set_val_dirpath(None)
        self.set_train_batch_size(1)
        self._setup_dop(DOPTrainConfig.TEST_COCO_NORM_CONST_BY_LAYER[str(self._layer_number)], AUXTrainConfig.MODEL)

        eval_dirpath = PathUtils.join(PathUtils.get_out_eval_coco(), self._get_sub_dirname(r_num, e_num))
        FileUtils.create_dir(eval_dirpath)
        self._eval(eval_dirpath, r_num, e_num)

    def eval_imagenet_svm(self, r_num, e_num):
        self.set_train_dirpath(DOPTrainConfig.EVAL_IMAGENET_DATASET_DIRPATH)
        self.set_val_dirpath(None)
        self.set_train_batch_size(500)
        self._setup_dop(DOPTrainConfig.TEST_IMAGENET_NORM_CONST_BY_LAYER[str(self._layer_number)], AUXTrainConfig.MODEL)

        self._dop_module.set_svm_mode()

        eval_dirpath = PathUtils.join(PathUtils.get_out_eval_imagenet(), self._get_sub_dirname(r_num, e_num))
        if not FileUtils.check_is_dir(eval_dirpath):
            FileUtils.create_dir(eval_dirpath)

        self._eval(eval_dirpath, r_num, e_num)

    def eval_isola(self, r_num, e_num):
        self._setup_dop(DOPTrainConfig.TEST_ISOLA_NORM_CONST_BY_LAYER[str(self._layer_number)], AUXTrainConfig.MODEL)

        eval_dirpath = PathUtils.join(PathUtils.get_out_eval_isola(), self._get_sub_dirname(r_num, e_num))
        FileUtils.create_dir(eval_dirpath)
        self._eval(eval_dirpath, r_num, e_num)


if __name__ == '__main__':
    pass

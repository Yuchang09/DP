from src.modules.generic_module import DatasetSampler
from utils.config_utils import DOPTrainConfig


class BaseTrainer:
    def __init__(self):
        self._train_dirpath = DOPTrainConfig.TRAIN_DIRPATH
        self._val_dirpath = DOPTrainConfig.VAL_DIRPATH

        self._train_batch_size = DOPTrainConfig.TRAIN_BATCH_SIZE
        self._val_batch_size = DOPTrainConfig.VAL_BATCH_SIZE

        self._num_workers = DOPTrainConfig.NUM_WORKERS

        self._backbone = DOPTrainConfig.BACKBONE
        self._backbone_weights_path = DOPTrainConfig.BACKBONE_WEIGHTS_PATH

    def set_train_dirpath(self, train_dirpath):
        self._train_dirpath = train_dirpath

    def set_val_dirpath(self, val_dirpath):
        self._val_dirpath = val_dirpath

    def set_train_batch_size(self, train_batch_size):
        self._train_batch_size = train_batch_size

    def set_val_batch_size(self, val_batch_size):
        self._val_batch_size = val_batch_size

    @staticmethod
    def empty_sampler(dataset_dirpath):
        return

    @staticmethod
    def dataset_sampler(dataset_dirpath):
        DatasetSampler.uniform_sampler(DOPTrainConfig.TRAIN_DIRPATH,
                                       dataset_dirpath,
                                       DOPTrainConfig.NUM_IMG_PER_CLASS)

    def train(self, run_num):
        pass

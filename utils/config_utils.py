from utils.path_utils import PathUtils
from utils.torch_utils import BackboneModelType
from enum import Enum


class DOPTrainDatasetType(Enum):
    COCO = 'coco'
    IMAGENET = "imagenet"
    ISOLA = "isola"


class AUXModelType:
    OLSHAUSEN = "olshausen"
    TK_AE = "tk_autoencoder"
    SP_AE = "sp_autoencoder"
    VAE = "v_autoencoder"
    AE = "autoencoder"


class DOPTrainConfig:
    # ---------- PATHS ----------
    TRAIN_DIRPATH = PathUtils.get_misha_dataset_dirpath(DOPTrainDatasetType.IMAGENET.value)
    VAL_DIRPATH = PathUtils.get_wustl_dataset_dirpath(DOPTrainDatasetType.IMAGENET.value)
    EVAL_IMAGENET_DATASET_DIRPATH = PathUtils.get_wustl_dataset_dirpath(DOPTrainDatasetType.IMAGENET.value)
    EVAL_COCO_DATASET_DIRPATH = PathUtils.get_wustl_dataset_dirpath(DOPTrainDatasetType.COCO.value)

    OUT_DOP_RESULTS_FILENAME = "dop_results.npy"
    OUT_DOP_PARAMS_FILENAME = "dop_params.pt"
    OUT_SVM_FILENAME = "dop_svm_scores.csv"

    # ---------- DATA ----------
    NORM_CONST_BY_LAYER = {"1": 0.0,
                           "2": 0.0,
                           "3": 0.0,
                           "4": 0.0,
                           "5": 0.0,
                           "6": 0.0,
                           "7": 0.0,
                           "8": 0.0}

    TEST_IMAGENET_NORM_CONST_BY_LAYER = {"1": 0.0,
                                         "2": 0.0,
                                         "3": 0.0,
                                         "4": 0.0,
                                         "5": 0.0,
                                         "6": 0.0,
                                         "7": 0.0,
                                         "8": 0.0}

    TEST_COCO_NORM_CONST_BY_LAYER = {"1": 0.0,
                                     "2": 0.0,
                                     "3": 0.0,
                                     "4": 0.0,
                                     "5": 0.0,
                                     "6": 0.0,
                                     "7": 0.0}

    TEST_ISOLA_NORM_CONST_BY_LAYER = {"1": 0.0,
                                      "2": 0.0,
                                      "3": 0.0,
                                      "4": 0.0,
                                      "5": 0.0,
                                      "6": 0.0,
                                      "7": 0.0}

    # ---------- BACKBONE ----------
    BACKBONE = BackboneModelType.ALEXNET
    BACKBONE_WEIGHTS_PATH = None

    # ---------- DOP ----------
    DOP_INPUTS_LEN = 1000
    LOG_FREQ = 1
    NUM_WORKERS = 8
    TRAIN_BATCH_SIZE = 1024
    VAL_BATCH_SIZE = 1
    TOTAL_EPOCHS = 60

    SAVE_DOP_OUT_MIN_EPOCH = 0
    SAVE_DOP_OUT_MAX_EPOCH = 60

    DATA_LOADER_RELOAD_FREQ = 0
    NUM_IMG_PER_CLASS = 100


class AUXTrainConfig:
    MODEL = AUXModelType.AE
    DATASET_TYPE = DOPTrainDatasetType.IMAGENET

    NEURONS_LEN = 800
    NEURONS_LR = 1e-5
    LAMBDA = 0.005

    # Olshausen specific
    BASIS_LR = 1e-3
    ITER_MAX = 1000
    TOLERANCE = 1e-3

    # Batch TopK Autoencoder specific
    BATCH_TOP_K = 50


class DOPEvalConfig:
    TOTAL_EVAL_LOOPS = 500
    NUM_WORKERS = 1

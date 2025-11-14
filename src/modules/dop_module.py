import numpy as np
import torch

from enum import Enum
from lightning import LightningModule
from typing import Any

from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

from src.networks.alexnet import AlexNet
from src.networks.vgg import VGG
from src.networks.aux_models import AUXOlshausenFieldModel, AUXAutoencoderModel, AUXTopKAutoencoderModel, \
    AUXVariationalAutoencoderModel
from src.networks.aux_models import AUXSparseAutoencoderModel
from src.networks.aux_models import AUXModelOutput
from src.networks.resnet import ResNet
from utils.compute_utils import ComputeUtils
from utils.config_utils import DOPTrainConfig, DOPEvalConfig
from utils.msg_utils import Msg
from utils.torch_utils import BackboneModelType


class DOPParamKeys(Enum):
    AUX_BATCH_SIZE = 'aux_batch_size'
    AUX_NORM_CONST = 'aux_norm_const'

    AUX_INPUTS_LEN = 'aux_inputs_len'
    AUX_NEURONS_LEN = 'aux_neurons_len'
    AUX_NEURONS_LR = 'aux_neurons_lr'
    AUX_LAMBDA = 'aux_lambda'

    # Olshausen
    AUX_BASIS_LR = 'aux_basis_lr'
    AUX_BASIS = 'aux_basis'
    AUX_TOLERANCE = 'aux_tolerance'
    AUX_ITERS_MAX = 'aux_iters_max'

    # AutoEncoder
    AUX_MODEL_STATE_DICT = 'model_state_dict'


class _DOPModuleMode:
    TRAIN = 'train'
    VALIDATION = 'validation'
    TEST = 'test'
    SVM = 'svm'


class DOPModelOutput:
    BATCH_MEAN = 'BATCH_MEAN'
    BATCH_DISTINCTIVENESS_SCORE = 'DISTINCTIVENESS_SCORE'
    BATCH_MEAN_RECON_ERROR = 'BATCH_MEAN_RECON_ERROR'
    BATCH_MSE_RECON_ERROR = 'BATCH_MSE_RECON_ERROR'
    BATCH_AUX_SPEC_ERROR = 'BATCH_AUX_SPEC_ERROR'
    NUM_ACTIVATED = 'NUM_ACTIVATED'

    DISTINCTIVENESS_TOP1 = 'DISTINCTIVENESS_TOP1'
    DISTINCTIVENESS_TOP5 = 'DISTINCTIVENESS_TOP5'

    SVM_SCORE = 'SVM_SCORE'

    ITER_NUM = 'ITER_NUM'
    EPOCH_NUM = 'EPOCH_NUM'
    BATCH_NUM = 'BATCH_NUM'

    IMG_FILEPATH = 'IMG_FILEPATH'


class DOPModule(LightningModule):

    def __init__(self, backbone_type, backbone_pretrained_path, layer_number,
                 dop_batch_size, dop_inputs_len, dop_norm_const):

        super().__init__()

        self._layer_number = layer_number

        self._dop_batch_size = dop_batch_size
        self._dop_inputs_len = dop_inputs_len
        self._dop_norm_const = dop_norm_const

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._backbone = self._load_backbone_model(backbone_type, backbone_pretrained_path)
        self._backbone.to(self._device)
        self._backbone.eval()
        for param in self._backbone.parameters():
            param.requires_grad = False

        self._aux_model = None

        self._mode = _DOPModuleMode.TRAIN

        self._dop_svm_score = -99
        self._dop_train_results_list = []
        self._dop_test_results_list = []
        self._dop_results_dict = dict()

        self._dop_params_dict_dict = dict()

    @staticmethod
    def _load_backbone_model(backbone_type, backbone_pretrained_path):
        if backbone_type == BackboneModelType.ALEXNET:
            return AlexNet.get_model(model_pth_filepath=backbone_pretrained_path)
        elif backbone_type == BackboneModelType.RESNET:
            return ResNet.get_model(model_pth_filepath=backbone_pretrained_path)
        elif backbone_type == BackboneModelType.VGG:
            return VGG.get_model(model_pth_filepath=backbone_pretrained_path)
        else:
            Msg.print_error("ERROR [DOPTrainer]: backbone model requested is not implemented")
            assert False

    def _process_backbone_output(self):
        backbone_output = self._backbone.get_output_by_layer_num(self._layer_number)
        backbone_output = backbone_output.view(backbone_output.size(0), -1)

        # subsample the output
        sampled_indices = torch.rand(*backbone_output.shape, device=self.device).argsort(-1)
        sampled_backbone_output = torch.gather(backbone_output, -1, sampled_indices)
        sampled_backbone_output = sampled_backbone_output[:, :self._dop_inputs_len]

        distinctiveness_score = torch.mean(torch.norm(sampled_backbone_output, p=2, dim=1))

        # normalization
        sampled_backbone_output -= self._dop_norm_const

        return sampled_backbone_output, distinctiveness_score

    def _aux_call(self, batch_input, dop_mode, num_runs=1):
        return {}

    def _training_log(self, dop_output_dict):
        self.log_dict(dop_output_dict, on_step=None, logger=True, batch_size=self._dop_batch_size)
        self._dop_train_results_list = dop_output_dict.copy()

    def _validation_log(self, dop_output_dict):
        self.log_dict(dop_output_dict, on_step=None, logger=True, batch_size=1)

    def _testing_log(self, dop_output_dict):
        results_dict = {}

        for key, value in dop_output_dict.items():
            if torch.is_tensor(value):
                results_dict[key] = value.detach().cpu().numpy()
            else:
                results_dict[key] = value

        self._dop_test_results_list.append(results_dict)

    def configure_optimizers(self) -> Any:
        return None

    def forward(self, x):
        self._aux_call(x, dop_mode=_DOPModuleMode.TEST)
        predicted = self._aux_model.get_prediction()
        return predicted

    def training_step(self, batch_input, batch_idx):
        pass

    def validation_step(self, batch_input, batch_idx):
        pass

    def test_step(self, batch_input, batch_idx):
        batch_img_data, batch_img_class_id, filepath = batch_input

        with torch.no_grad():

            if self._mode == _DOPModuleMode.SVM:
                self._backbone(batch_img_data)
                backbone_output = self._backbone.get_output_by_layer_num(self._layer_number)
                backbone_output = backbone_output.view(backbone_output.size(0), -1)

                svm_scores = []
                for _ in range(100):
                    sampled_indices = torch.randperm(backbone_output.shape[1])[:1000]

                    self._aux_model(backbone_output[:, sampled_indices], dop_mode=_DOPModuleMode.TEST)

                    dop_out = self._aux_model.get_z_layer().cpu().numpy()
                    dop_ids = batch_img_class_id.cpu().numpy()

                    svm = SVC(kernel='linear', C=1.0)
                    scores = cross_val_score(svm, dop_out, dop_ids, cv=5, n_jobs=DOPEvalConfig.NUM_WORKERS)
                    svm_scores.append(ComputeUtils.compute_mean(scores).item())

                self.set_svm_score(ComputeUtils.compute_mean(svm_scores))

                # within_class_cor_list = []
                # between_class_cor_list = []
                #
                # for index1, index2 in ComputeUtils.get_unique_combinations(dop_out, 2):
                #     out1, out2 = dop_out[index1], dop_out[index2]
                #     corr = ComputeUtils.compute_pearson_cor(out1, out2)[0]
                #
                #     if dop_ids[index1] == dop_ids[index2]:
                #         within_class_cor_list.append(corr)
                #     else:
                #         between_class_cor_list.append(corr)
                #
                # avg_within = ComputeUtils.compute_mean(within_class_cor_list)
                # avg_between = ComputeUtils.compute_mean(between_class_cor_list)
                # self.set_svm_score(avg_within.item() - avg_between.item())
                return

        dop_model_output = self._aux_call(batch_img_data, _DOPModuleMode.TEST, DOPEvalConfig.TOTAL_EVAL_LOOPS)
        dop_model_output[DOPModelOutput.IMG_FILEPATH] = filepath
        self._testing_log(dop_model_output)

    def on_train_epoch_end(self):
        actual_epoch_num = self.current_epoch + 1

        condition1 = DOPTrainConfig.SAVE_DOP_OUT_MIN_EPOCH <= actual_epoch_num <= DOPTrainConfig.SAVE_DOP_OUT_MAX_EPOCH
        condition_end = actual_epoch_num == DOPTrainConfig.TOTAL_EPOCHS
        if condition1 or condition_end:
            self._dop_results_dict[actual_epoch_num] = self._dop_train_results_list.copy()
            self._dop_params_dict_dict[actual_epoch_num] = self.get_aux_params_as_dict().copy()

    def on_test_epoch_end(self):
        self._dop_results_dict[self.current_epoch] = self._dop_test_results_list.copy()
        self._dop_params_dict_dict[self.current_epoch] = self.get_aux_params_as_dict().copy()

    def load_aux_params_from_dict(self, aux_params_dict):
        self._aux_model.set_aux_inputs_len(aux_params_dict[DOPParamKeys.AUX_INPUTS_LEN])
        self._aux_model.set_aux_neurons_len(aux_params_dict[DOPParamKeys.AUX_NEURONS_LEN])
        self._aux_model.set_aux_neurons_lr(aux_params_dict[DOPParamKeys.AUX_NEURONS_LR])
        self._aux_model.set_aux_lambda(aux_params_dict[DOPParamKeys.AUX_LAMBDA])
        self._aux_model.set_aux_batch_size(aux_params_dict[DOPParamKeys.AUX_BATCH_SIZE])

    def is_svm_mode(self):
        return self._mode == _DOPModuleMode.SVM

    def set_svm_mode(self):
        self._mode = _DOPModuleMode.SVM

    def set_svm_score(self, svm_score):
        self._dop_svm_score = svm_score

    def get_svm_score(self):
        return self._dop_svm_score

    def get_aux_params_as_dict(self):
        aux_params_dict = dict()
        aux_params_dict[DOPParamKeys.AUX_INPUTS_LEN] = self._aux_model.get_aux_inputs_len()
        aux_params_dict[DOPParamKeys.AUX_NEURONS_LEN] = self._aux_model.get_aux_neurons_len()
        aux_params_dict[DOPParamKeys.AUX_NEURONS_LR] = self._aux_model.get_aux_neurons_lr()
        aux_params_dict[DOPParamKeys.AUX_LAMBDA] = self._aux_model.get_aux_lambda()
        aux_params_dict[DOPParamKeys.AUX_BATCH_SIZE] = self._aux_model.get_aux_batch_size()
        aux_params_dict[DOPParamKeys.AUX_NORM_CONST] = self._dop_norm_const
        return aux_params_dict

    def get_dop_results_dict(self):
        return self._dop_results_dict

    def get_dop_params_dict(self):
        return self._dop_params_dict_dict


class DOPOlshausenModule(DOPModule):
    def __init__(self, backbone_type, backbone_pretrained_path, layer_number,
                 dop_batch_size, dop_inputs_len, dop_norm_const,
                 aux_neurons_len, aux_basis_lr, aux_neurons_lr, aux_lambda, aux_tolerance, aux_iters_max):

        super().__init__(backbone_type, backbone_pretrained_path, layer_number,
                         dop_batch_size, dop_inputs_len, dop_norm_const)

        self._aux_neurons_len = aux_neurons_len
        self._aux_basis_lr = aux_basis_lr
        self._aux_neurons_lr = aux_neurons_lr

        self._aux_lambda = aux_lambda

        self._aux_tolerance = aux_tolerance
        self._aux_iters_max = aux_iters_max

        self._aux_model = AUXOlshausenFieldModel(aux_inputs_len=self._dop_inputs_len,
                                                 aux_neurons_len=self._aux_neurons_len,
                                                 aux_neurons_lr=self._aux_neurons_lr,
                                                 aux_basis_lr=self._aux_basis_lr,
                                                 aux_lambda=self._aux_lambda,
                                                 aux_batch_size=self._dop_batch_size,
                                                 device=self._device)

    def _aux_call(self, batch_input, dop_mode, num_runs=1):
        self._backbone(batch_input)
        processed_backbone_output, batch_distinctiveness_score = self._process_backbone_output()

        self._aux_model.initialize_neurons()
        if dop_mode == _DOPModuleMode.TRAIN:
            self._aux_model.normalize_rows()

        prev_aux_neurons = self._aux_model.get_aux_neurons()

        aux_model_output = None
        return_iter_num = 0
        for i in range(self._aux_iters_max):
            Msg.print_info(f'\t{i + 1} of {self._aux_iters_max}')

            aux_model_output = self._aux_model(processed_backbone_output, training=False)

            curr_aux_neurons = aux_model_output[AUXModelOutput.AUX_NEURONS]
            diff_aux_neurons = curr_aux_neurons - prev_aux_neurons
            d_norm = torch.norm(diff_aux_neurons, p=2) / (self._aux_tolerance + torch.norm(prev_aux_neurons, p=2))

            if i > 20 and d_norm < self._aux_tolerance:
                if dop_mode == _DOPModuleMode.TRAIN:
                    aux_model_output = self._aux_model(processed_backbone_output, training=True)
                return_iter_num = i
                break

            if i >= self._aux_iters_max - 2:
                Msg.print_info("INFO [_update_latents]: failed to converge, reached max aux iters")
                return_iter_num = i
                break

            prev_aux_neurons = curr_aux_neurons.detach().clone()

        dop_model_output = dict()
        dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] = aux_model_output[AUXModelOutput.MSE_RECON_ERROR]
        dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR] = aux_model_output[AUXModelOutput.MEAN_RECON_ERROR]
        dop_model_output[DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE] = batch_distinctiveness_score
        dop_model_output[DOPModelOutput.ITER_NUM] = return_iter_num

        return dop_model_output

    def training_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        with torch.no_grad():
            dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.TRAIN)

        dop_model_output[DOPModelOutput.EPOCH_NUM] = self.current_epoch
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx

        self._training_log(dop_model_output)

        return None

    def configure_optimizers(self) -> Any:
        return None

    def load_aux_params_from_dict(self, aux_params_dict):
        super(DOPOlshausenModule, self).load_aux_params_from_dict(aux_params_dict)

        self._aux_model.set_aux_basis(aux_params_dict[DOPParamKeys.AUX_BASIS])
        self._aux_model.set_aux_basis_lr(aux_params_dict[DOPParamKeys.AUX_BASIS_LR])

        self._aux_iters_max = aux_params_dict[DOPParamKeys.AUX_ITERS_MAX]
        self._aux_tolerance = aux_params_dict[DOPParamKeys.AUX_TOLERANCE]

    def get_aux_params_as_dict(self):
        dop_params_dict = super(DOPOlshausenModule, self).get_aux_params_as_dict()

        dop_params_dict[DOPParamKeys.AUX_BASIS] = self._aux_model.get_aux_basis()
        dop_params_dict[DOPParamKeys.AUX_BASIS_LR] = self._aux_model.get_aux_basis_lr()

        dop_params_dict[DOPParamKeys.AUX_ITERS_MAX] = self._dop_iters_max
        dop_params_dict[DOPParamKeys.AUX_TOLERANCE] = self._dop_tolerance

        return dop_params_dict


class DOPTopKAutoencoderModule(DOPModule):
    def __init__(self, backbone_type, backbone_pretrained_path, layer_number,
                 dop_batch_size, dop_inputs_len, dop_norm_const,
                 aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_tk):
        super().__init__(backbone_type, backbone_pretrained_path, layer_number,
                         dop_batch_size, dop_inputs_len, dop_norm_const)

        self._aux_neurons_len = aux_neurons_len
        self._aux_neurons_lr = aux_neurons_lr
        self._aux_lambda = aux_lambda
        self._aux_batch_tk = aux_batch_tk
        self._aux_model = AUXTopKAutoencoderModel(aux_inputs_len=self._dop_inputs_len,
                                                  aux_neurons_len=self._aux_neurons_len,
                                                  aux_neurons_lr=self._aux_neurons_lr,
                                                  aux_lambda=self._aux_lambda,
                                                  aux_batch_size=self._dop_batch_size,
                                                  aux_batch_tk=self._aux_batch_tk,
                                                  device=self._device)

    def _aux_call(self, batch_input, dop_mode, num_runs=1):
        avg_batch_mse_recon_error = 0
        avg_batch_aux_spec_error = 0
        avg_num_activated = 0
        avg_batch_distinctiveness_score = 0
        avg_batch_mean = 0

        for _ in range(num_runs):
            with torch.no_grad():
                self._backbone(batch_input)
                processed_backbone_output, batch_distinctiveness_score = self._process_backbone_output()

            aux_model_output = self._aux_model(processed_backbone_output, dop_mode)

            avg_batch_mse_recon_error += aux_model_output[AUXModelOutput.MSE_RECON_ERROR]
            avg_batch_aux_spec_error += aux_model_output[AUXModelOutput.SPARSITY_LOSS]
            avg_num_activated += aux_model_output[AUXModelOutput.NUM_ACTIVATED]
            avg_batch_distinctiveness_score += batch_distinctiveness_score
            avg_batch_mean += processed_backbone_output.mean()

        avg_batch_mse_recon_error /= num_runs
        avg_batch_aux_spec_error /= num_runs
        avg_num_activated /= num_runs
        avg_batch_distinctiveness_score /= num_runs
        avg_batch_mean /= num_runs

        dop_model_output = dict()
        dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] = avg_batch_mse_recon_error
        dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR] = avg_batch_aux_spec_error
        dop_model_output[DOPModelOutput.NUM_ACTIVATED] = avg_num_activated
        dop_model_output[DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE] = avg_batch_distinctiveness_score
        dop_model_output[DOPModelOutput.BATCH_MEAN] = avg_batch_mean

        return dop_model_output

    def configure_optimizers(self):
        return torch.optim.Adam(self._aux_model.parameters(), lr=self._aux_neurons_lr)

    def training_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.TRAIN)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx
        self._training_log(dop_model_output)

        return (dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] +
                dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR])

    def load_aux_params_from_dict(self, aux_params_dict):
        super().load_aux_params_from_dict(aux_params_dict)
        self._aux_model.load_model_state_dict(aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT])

    def get_aux_params_as_dict(self):
        aux_params_dict = super().get_aux_params_as_dict()
        aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT] = self._aux_model.get_model_state_dict()
        return aux_params_dict


class DOPSparseAutoencoderModule(DOPModule):
    def __init__(self, backbone_type, backbone_pretrained_path, layer_number,
                 dop_batch_size, dop_inputs_len, dop_norm_const,
                 aux_neurons_len, aux_neurons_lr, aux_lambda):
        super().__init__(backbone_type, backbone_pretrained_path, layer_number,
                         dop_batch_size, dop_inputs_len, dop_norm_const)

        self._aux_neurons_len = aux_neurons_len
        self._aux_neurons_lr = aux_neurons_lr
        self._aux_lambda = aux_lambda
        self._aux_model = AUXSparseAutoencoderModel(aux_inputs_len=self._dop_inputs_len,
                                                    aux_neurons_len=self._aux_neurons_len,
                                                    aux_neurons_lr=self._aux_neurons_lr,
                                                    aux_lambda=self._aux_lambda,
                                                    aux_batch_size=self._dop_batch_size,
                                                    device=self._device)

    def _aux_call(self, batch_input, dop_mode, num_runs=1):
        avg_batch_mse_recon_error = 0
        avg_batch_aux_spec_error = 0
        avg_num_activated = 0
        avg_batch_distinctiveness_score = 0
        avg_batch_mean = 0

        for _ in range(num_runs):
            with torch.no_grad():
                self._backbone(batch_input)
                processed_backbone_output, batch_distinctiveness_score = self._process_backbone_output()

            aux_model_output = self._aux_model(processed_backbone_output, dop_mode)

            avg_batch_mse_recon_error += aux_model_output[AUXModelOutput.MSE_RECON_ERROR]
            avg_batch_aux_spec_error += aux_model_output[AUXModelOutput.SPARSITY_LOSS]
            avg_num_activated += aux_model_output[AUXModelOutput.NUM_ACTIVATED]
            avg_batch_distinctiveness_score += batch_distinctiveness_score
            avg_batch_mean += processed_backbone_output.mean()

        avg_batch_mse_recon_error /= num_runs
        avg_batch_aux_spec_error /= num_runs
        avg_num_activated /= num_runs
        avg_batch_distinctiveness_score /= num_runs
        avg_batch_mean /= num_runs

        dop_model_output = dict()
        dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] = avg_batch_mse_recon_error
        dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR] = avg_batch_aux_spec_error
        dop_model_output[DOPModelOutput.NUM_ACTIVATED] = avg_num_activated
        dop_model_output[DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE] = avg_batch_distinctiveness_score
        dop_model_output[DOPModelOutput.BATCH_MEAN] = avg_batch_mean

        return dop_model_output

    def configure_optimizers(self):
        return torch.optim.Adam(self._aux_model.parameters(), lr=self._aux_neurons_lr)

    def training_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.TRAIN)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx
        self._training_log(dop_model_output)

        return (dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] +
                dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR])

    def validation_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.VALIDATION)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx

        loss = (dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] +
                dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR])

        dop_model_output = {f"VAL_{k}": v for k, v in dop_model_output.items()}
        self._validation_log(dop_model_output)

        return loss

    def load_aux_params_from_dict(self, aux_params_dict):
        super().load_aux_params_from_dict(aux_params_dict)
        self._aux_model.load_model_state_dict(aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT])

    def get_aux_params_as_dict(self):
        aux_params_dict = super().get_aux_params_as_dict()
        aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT] = self._aux_model.get_model_state_dict()
        return aux_params_dict


class DOPVarAutoencoderModule(DOPModule):
    def __init__(self, backbone_type, backbone_pretrained_path, layer_number,
                 dop_batch_size, dop_inputs_len, dop_norm_const,
                 aux_neurons_len, aux_neurons_lr, aux_lambda):
        super().__init__(backbone_type, backbone_pretrained_path, layer_number,
                         dop_batch_size, dop_inputs_len, dop_norm_const)

        self._aux_neurons_len = aux_neurons_len
        self._aux_neurons_lr = aux_neurons_lr
        self._aux_lambda = aux_lambda
        self._aux_model = AUXVariationalAutoencoderModel(aux_inputs_len=self._dop_inputs_len,
                                                         aux_neurons_len=self._aux_neurons_len,
                                                         aux_neurons_lr=self._aux_neurons_lr,
                                                         aux_lambda=self._aux_lambda,
                                                         aux_batch_size=self._dop_batch_size,
                                                         device=self._device)

    def _aux_call(self, batch_input, dop_mode, num_runs=1):
        avg_batch_mse_recon_error = 0
        avg_batch_aux_spec_error = 0
        avg_batch_distinctiveness_score = 0
        avg_batch_mean = 0

        for _ in range(num_runs):
            with torch.no_grad():
                self._backbone(batch_input)
                processed_backbone_output, batch_distinctiveness_score = self._process_backbone_output()

            aux_model_output = self._aux_model(processed_backbone_output, dop_mode)

            avg_batch_mse_recon_error += aux_model_output[AUXModelOutput.MSE_RECON_ERROR]
            avg_batch_aux_spec_error += aux_model_output[AUXModelOutput.ELBO]
            avg_batch_distinctiveness_score += batch_distinctiveness_score
            avg_batch_mean += processed_backbone_output.mean()

        avg_batch_mse_recon_error /= num_runs
        avg_batch_aux_spec_error /= num_runs
        avg_batch_distinctiveness_score /= num_runs
        avg_batch_mean /= num_runs

        dop_model_output = dict()
        dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] = avg_batch_mse_recon_error
        dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR] = avg_batch_aux_spec_error
        dop_model_output[DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE] = avg_batch_distinctiveness_score
        dop_model_output[DOPModelOutput.BATCH_MEAN] = avg_batch_mean

        return dop_model_output

    def configure_optimizers(self):
        return torch.optim.Adam(self._aux_model.parameters(), lr=self._aux_neurons_lr)

    def training_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.TRAIN)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx
        self._training_log(dop_model_output)

        return dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR]

    def validation_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.VALIDATION)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx

        loss = dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR]

        dop_model_output = {f"VAL_{k}": v for k, v in dop_model_output.items()}
        self._validation_log(dop_model_output)

        return loss

    def load_aux_params_from_dict(self, aux_params_dict):
        super().load_aux_params_from_dict(aux_params_dict)
        self._aux_model.load_model_state_dict(aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT])

    def get_aux_params_as_dict(self):
        aux_params_dict = super().get_aux_params_as_dict()
        aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT] = self._aux_model.get_model_state_dict()
        return aux_params_dict


class DOPAutoencoderModule(DOPModule):
    def __init__(self, backbone_type, backbone_pretrained_path, layer_number,
                 dop_batch_size, dop_inputs_len, dop_norm_const,
                 aux_neurons_len, aux_neurons_lr, aux_lambda):
        super().__init__(backbone_type, backbone_pretrained_path, layer_number,
                         dop_batch_size, dop_inputs_len, dop_norm_const)

        self._aux_neurons_len = aux_neurons_len
        self._aux_neurons_lr = aux_neurons_lr
        self._aux_lambda = aux_lambda
        self._aux_model = AUXAutoencoderModel(aux_inputs_len=self._dop_inputs_len,
                                              aux_neurons_len=self._aux_neurons_len,
                                              aux_neurons_lr=self._aux_neurons_lr,
                                              aux_lambda=self._aux_lambda,
                                              aux_batch_size=self._dop_batch_size,
                                              device=self._device)

    def _aux_call(self, batch_input, dop_mode, num_runs=1):
        avg_batch_mse_recon_error = 0
        avg_batch_aux_spec_error = 0
        avg_batch_distinctiveness_score = 0
        avg_batch_mean = 0
        # decoded = []

        for _ in range(num_runs):
            with torch.no_grad():
                self._backbone(batch_input)
                processed_backbone_output, batch_distinctiveness_score = self._process_backbone_output()

            aux_model_output = self._aux_model(processed_backbone_output, dop_mode)

            avg_batch_mse_recon_error += aux_model_output[AUXModelOutput.MSE_RECON_ERROR]
            avg_batch_aux_spec_error += aux_model_output[AUXModelOutput.MEAN_RECON_ERROR]
            avg_batch_distinctiveness_score += batch_distinctiveness_score
            avg_batch_mean += processed_backbone_output.mean()
            # decoded = processed_backbone_output

        avg_batch_mse_recon_error /= num_runs
        avg_batch_aux_spec_error /= num_runs
        avg_batch_distinctiveness_score /= num_runs
        avg_batch_mean /= num_runs

        dop_model_output = dict()
        dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR] = avg_batch_mse_recon_error
        dop_model_output[DOPModelOutput.BATCH_AUX_SPEC_ERROR] = avg_batch_aux_spec_error
        dop_model_output[DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE] = avg_batch_distinctiveness_score
        dop_model_output[DOPModelOutput.BATCH_MEAN] = avg_batch_mean
        # dop_model_output[DOPModelOutput.DECODED] = decoded

        return dop_model_output

    def configure_optimizers(self):
        return torch.optim.Adam(self._aux_model.parameters(), lr=self._aux_neurons_lr)

    def training_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.TRAIN)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx
        self._training_log(dop_model_output)

        return dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR]

    def validation_step(self, batch_input, batch_idx):
        batch_img_data, _, _ = batch_input

        dop_model_output = self._aux_call(batch_img_data, dop_mode=_DOPModuleMode.VALIDATION)
        dop_model_output[DOPModelOutput.BATCH_NUM] = batch_idx

        loss = dop_model_output[DOPModelOutput.BATCH_MSE_RECON_ERROR]

        dop_model_output = {f"VAL_{k}": v for k, v in dop_model_output.items()}
        self._validation_log(dop_model_output)

        return loss

    def load_aux_params_from_dict(self, aux_params_dict):
        super().load_aux_params_from_dict(aux_params_dict)
        self._aux_model.load_model_state_dict(aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT])

    def get_aux_params_as_dict(self):
        aux_params_dict = super().get_aux_params_as_dict()
        aux_params_dict[DOPParamKeys.AUX_MODEL_STATE_DICT] = self._aux_model.get_model_state_dict()
        return aux_params_dict

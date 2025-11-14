import torch
import torch.nn as nn


class AUXModelOutput:
    AUX_NEURONS = 'SPN_NEURONS'

    MEAN_RECON_ERROR = 'MEAN_RECON_ERROR'
    MSE_RECON_ERROR = 'MSE_RECON_ERROR'

    # DECODED = 'DECODED'

    ELBO = 'ELBO'

    SPARSITY_LOSS = 'SPARSITY_LOSS'
    NUM_ACTIVATED = 'NUM_ACTIVATED'


class AUXModel:
    def __init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device):
        self._aux_inputs_len = aux_inputs_len
        self._aux_neurons_len = aux_neurons_len
        self._aux_neurons_lr = aux_neurons_lr
        self._aux_lambda = aux_lambda
        self._aux_batch_size = aux_batch_size

        self._aux_neurons = None

        self._device = device

    def get_prediction(self):
        pass

    def get_aux_inputs_len(self):
        return self._aux_inputs_len

    def get_aux_neurons_len(self):
        return self._aux_neurons_len

    def get_aux_neurons_lr(self):
        return self._aux_neurons_lr

    def get_aux_lambda(self):
        return self._aux_lambda

    def get_aux_batch_size(self):
        return self._aux_batch_size

    def get_z_layer(self):
        return self._aux_neurons

    def set_aux_inputs_len(self, aux_inputs_len):
        self._aux_inputs_len = aux_inputs_len

    def set_aux_neurons_len(self, aux_neurons_len):
        self._aux_neurons_len = aux_neurons_len

    def set_aux_neurons_lr(self, aux_neurons_lr):
        self._aux_neurons_lr = aux_neurons_lr

    def set_aux_lambda(self, aux_lambda):
        self._aux_lambda = aux_lambda

    def set_aux_batch_size(self, aux_batch_size):
        self._aux_batch_size = aux_batch_size


class AUXOlshausenFieldModel(AUXModel):
    def __init__(self, aux_inputs_len, aux_neurons_len, aux_basis_lr, aux_neurons_lr, aux_lambda, aux_batch_size,
                 device):
        super().__init__(aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device)

        self._aux_basis_lr = aux_basis_lr

        aux_basis = torch.randn(self._aux_inputs_len, self._aux_neurons_len, device=self._device)
        scale_factor = torch.sqrt(torch.tensor(1 / self._aux_neurons_len, dtype=torch.float32, device=self._device))
        self._aux_basis = scale_factor * aux_basis

        self._aux_neurons = torch.zeros(self._aux_batch_size, self._aux_neurons_len, device=self._device)

    def initialize_neurons(self):
        self._aux_neurons = torch.zeros(self._aux_batch_size, self._aux_neurons_len, device=self._device)

    def normalize_rows(self):
        epsilon = torch.tensor(1e-8, device=self._device)
        denominator = torch.max(torch.norm(self._aux_basis, dim=0, p=2, keepdim=True), epsilon)
        self._aux_basis = self._aux_basis / denominator

    @staticmethod
    def _soft_thresholding_func(x, aux_lambda):
        return torch.sign(x) * torch.maximum(torch.abs(x) - aux_lambda, torch.tensor(0.0, device=x.device))

    def __call__(self, batch_input, training=True):
        recon_error = batch_input - self._aux_neurons @ self._aux_basis.T

        aux_neurons = self._aux_neurons + self._aux_neurons_lr * recon_error @ self._aux_basis
        self._aux_neurons = AUXOlshausenFieldModel._soft_thresholding_func(aux_neurons, self._aux_lambda)

        if training:
            recon_error = batch_input - self._aux_neurons @ self._aux_basis.T
            diff_aux_basis = recon_error.T @ self._aux_neurons
            self._aux_basis += self._aux_basis_lr * diff_aux_basis

        mean_recon_error = torch.mean(recon_error)
        mse_recon_error = torch.mean(recon_error ** 2)

        aux_output = dict()
        aux_output[AUXModelOutput.MSE_RECON_ERROR] = mse_recon_error
        aux_output[AUXModelOutput.MEAN_RECON_ERROR] = mean_recon_error
        aux_output[AUXModelOutput.AUX_NEURONS] = self._aux_neurons
        return aux_output

    def get_prediction(self):
        return self._aux_neurons @ self._aux_basis.T

    def get_aux_neurons(self):
        return self._aux_neurons

    def get_aux_basis(self):
        return self._aux_basis

    def get_aux_basis_lr(self):
        return self._aux_basis_lr

    def set_aux_basis(self, aux_basis):
        self._aux_basis = aux_basis

    def set_aux_basis_lr(self, aux_basis_lr):
        self._aux_basis_lr = aux_basis_lr


class AUXTopKAutoencoderModel(AUXModel, nn.Module):
    def __init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda,
                 aux_batch_size, aux_batch_tk, device):
        nn.Module.__init__(self)
        AUXModel.__init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device)

        self.bias = nn.Parameter(torch.zeros(self._aux_inputs_len))

        self._aux_encoder = nn.Sequential(torch.nn.Linear(self._aux_inputs_len, self._aux_neurons_len)).to(self._device)
        self._aux_decoder = nn.Sequential(torch.nn.Linear(self._aux_neurons_len, self._aux_inputs_len)).to(self._device)

        self._aux_batch_tk = aux_batch_tk

        self._aux_output = dict()

    @staticmethod
    def _compute_stats(x, eps: float = 1e-5):
        mu = x.mean(dim=-1, keepdim=True)
        x -= mu
        std = x.std(dim=-1, keepdim=True)
        x /= (std + eps)
        return x, mu, std

    def __call__(self, batch_input, dop_mode):
        batch_input = batch_input.to(self._device)

        norm_batch_input, batch_mu, batch_std = self._compute_stats(batch_input)
        norm_batch_input = norm_batch_input - self.bias

        encoded = self._aux_encoder(norm_batch_input)

        tk = torch.topk(encoded, k=self._aux_batch_tk, dim=-1)
        tk_values = torch.nn.functional.relu(tk.values)
        aux_neurons = torch.zeros_like(encoded)
        aux_neurons.scatter_(-1, tk.indices, tk_values)

        if dop_mode == 'train':
            aux_neurons.retain_grad()

        decoded = self._aux_decoder(aux_neurons) + self.bias
        decoded = decoded * batch_std + batch_mu

        mse_recon_error = torch.nn.functional.mse_loss(decoded, batch_input) / torch.mean(batch_input ** 2)
        sparsity_loss = self._aux_lambda * (aux_neurons.abs().sum(dim=1) / batch_input.norm(dim=1)).mean()
        num_activated = (encoded.float() >= 1e-3).sum(dim=1).float().mean()

        aux_output = dict()
        aux_output[AUXModelOutput.MSE_RECON_ERROR] = mse_recon_error
        aux_output[AUXModelOutput.SPARSITY_LOSS] = sparsity_loss
        aux_output[AUXModelOutput.NUM_ACTIVATED] = num_activated
        return aux_output

    def forward(self, x):
        encoded = self._aux_encoder(x)
        decoded = self._aux_decoder(encoded)
        return decoded

    def get_prediction(self):
        return self._aux_decoder(self._aux_neurons)

    def get_model_state_dict(self):
        return {"encoder": {key: value.clone() for key, value in self._aux_encoder.state_dict().items()},
                "decoder": {key: value.clone() for key, value in self._aux_decoder.state_dict().items()}}

    def load_model_state_dict(self, input_state_dict):
        self._aux_encoder.load_state_dict(input_state_dict["encoder"])
        self._aux_decoder.load_state_dict(input_state_dict["decoder"])


class AUXSparseAutoencoderModel(AUXModel, nn.Module):
    def __init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device):
        nn.Module.__init__(self)
        AUXModel.__init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device)

        self._aux_encoder = nn.Sequential(
            torch.nn.Linear(self._aux_inputs_len, self._aux_neurons_len),
            nn.BatchNorm1d(self._aux_neurons_len),
            torch.nn.ReLU()
        ).to(self._device)

        self._aux_decoder = nn.Sequential(
            torch.nn.Linear(self._aux_neurons_len, self._aux_inputs_len),
            torch.nn.ReLU()
        ).to(self._device)

        self._aux_output = dict()

    def sparsity_penalty(self, batch_input):
        epsilon = 1e-3

        # l1-loss
        penalty = self._aux_lambda * (self._aux_neurons.abs().sum(dim=1) / batch_input.norm(dim=1)).mean()

        num_activated = (self._aux_neurons.float() >= epsilon).sum(dim=1).float().mean()
        return penalty, num_activated

    def __call__(self, batch_input, dop_mode):
        batch_input = batch_input.to(self._device)

        self._aux_neurons = self._aux_encoder(batch_input)
        if dop_mode == 'train':
            self._aux_neurons.retain_grad()

        decoded = self._aux_decoder(self._aux_neurons)

        mse_recon_error = torch.nn.functional.mse_loss(decoded, batch_input) / torch.mean(batch_input ** 2)
        sparsity_loss, num_activated = self.sparsity_penalty(batch_input)

        aux_output = dict()
        aux_output[AUXModelOutput.MSE_RECON_ERROR] = mse_recon_error
        aux_output[AUXModelOutput.SPARSITY_LOSS] = sparsity_loss
        aux_output[AUXModelOutput.NUM_ACTIVATED] = num_activated
        return aux_output

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def get_prediction(self):
        return self._aux_decoder(self._aux_neurons)

    def get_model_state_dict(self):
        return {"encoder": {key: value.clone() for key, value in self._aux_encoder.state_dict().items()},
                "decoder": {key: value.clone() for key, value in self._aux_decoder.state_dict().items()}}

    def load_model_state_dict(self, input_state_dict):
        self._aux_encoder.load_state_dict(input_state_dict["encoder"])
        self._aux_decoder.load_state_dict(input_state_dict["decoder"])


class AUXVariationalAutoencoderModel(AUXModel, nn.Module):
    def __init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device):
        nn.Module.__init__(self)
        AUXModel.__init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device)

        self._aux_encoder = nn.Sequential(
            torch.nn.Linear(self._aux_inputs_len, self._aux_neurons_len),
            nn.BatchNorm1d(self._aux_neurons_len),
            torch.nn.ReLU()
        ).to(self._device)

        self.fc_mu = nn.Linear(self._aux_neurons_len, self._aux_neurons_len)
        self.fc_var = nn.Linear(self._aux_neurons_len, self._aux_neurons_len)

        self._aux_decoder = nn.Sequential(
            torch.nn.Linear(self._aux_neurons_len, self._aux_inputs_len),
            torch.nn.ReLU()
        ).to(self._device)

        self.log_scale = nn.Parameter(torch.Tensor([0.0]))

        self._aux_output = dict()

    @staticmethod
    def compute_nll(decoded_x, input_x, log_scale):
        scale = torch.exp(log_scale)
        dist = torch.distributions.Normal(decoded_x, scale)
        log_pxz = dist.log_prob(input_x)
        return log_pxz.sum(dim=1)

    @staticmethod
    def compute_kl(z, mu, std):
        p = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(std))
        q = torch.distributions.Normal(mu, std)
        log_qzx = q.log_prob(z)
        log_pz = p.log_prob(z)
        kl = (log_qzx - log_pz)
        kl = kl.sum(-1)
        return kl

    def __call__(self, batch_input, dop_mode):
        batch_input = batch_input.to(self._device)

        encoded = self._aux_encoder(batch_input)

        mu, log_var = self.fc_mu(encoded), self.fc_var(encoded)
        std = torch.exp(log_var / 2)
        q = torch.distributions.Normal(mu, std)
        self._aux_neurons = q.rsample()

        decoded = self._aux_decoder(self._aux_neurons)

        mse_recon_error = torch.nn.functional.mse_loss(decoded, batch_input) / torch.mean(batch_input ** 2)

        kl_loss = AUXVariationalAutoencoderModel.compute_kl(self._aux_neurons, mu, std)
        nll_loss = AUXVariationalAutoencoderModel.compute_nll(decoded, batch_input, self.log_scale)
        elbo = (kl_loss - nll_loss).mean()

        aux_output = dict()
        aux_output[AUXModelOutput.MSE_RECON_ERROR] = mse_recon_error
        aux_output[AUXModelOutput.ELBO] = elbo
        return aux_output

    def forward(self, x):
        encoded = self._aux_encoder(x)
        mu, log_var = self.fc_mu(encoded), self.fc_var(encoded)
        std = torch.exp(log_var / 2)
        q = torch.distributions.Normal(mu, std)
        decoded = self._aux_decoder(q.rsample())
        return decoded

    def get_prediction(self):
        return self._aux_decoder(self._aux_neurons)

    def get_model_state_dict(self):
        return {"encoder": {key: value.clone() for key, value in self._aux_encoder.state_dict().items()},
                "decoder": {key: value.clone() for key, value in self._aux_decoder.state_dict().items()}}

    def load_model_state_dict(self, input_state_dict):
        self._aux_encoder.load_state_dict(input_state_dict["encoder"])
        self._aux_decoder.load_state_dict(input_state_dict["decoder"])


class AUXAutoencoderModel(AUXModel, nn.Module):
    def __init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device):
        nn.Module.__init__(self)
        AUXModel.__init__(self, aux_inputs_len, aux_neurons_len, aux_neurons_lr, aux_lambda, aux_batch_size, device)

        self._aux_encoder = nn.Sequential(
            torch.nn.Linear(self._aux_inputs_len, self._aux_neurons_len),
            nn.BatchNorm1d(self._aux_neurons_len),
            torch.nn.ReLU()
        ).to(self._device)

        self._aux_decoder = nn.Sequential(
            torch.nn.Linear(self._aux_neurons_len, self._aux_inputs_len),
            torch.nn.ReLU()
        ).to(self._device)

        self._aux_output = dict()

    def __call__(self, batch_input, dop_mode):
        batch_input = batch_input.to(self._device)

        self._aux_neurons = self._aux_encoder(batch_input)
        if dop_mode == 'train':
            self._aux_neurons.retain_grad()

        decoded = self._aux_decoder(self._aux_neurons)

        mse_recon_error = torch.nn.functional.mse_loss(decoded, batch_input) / torch.mean(batch_input ** 2)
        mean_recon_error = torch.mean(torch.abs(decoded - batch_input))

        aux_output = dict()
        aux_output[AUXModelOutput.MSE_RECON_ERROR] = mse_recon_error
        aux_output[AUXModelOutput.MEAN_RECON_ERROR] = mean_recon_error
        # aux_output[AUXModelOutput.DECODED] = decoded
        return aux_output

    def forward(self, x):
        encoded = self._aux_encoder(x)
        decoded = self._aux_decoder(encoded)
        return decoded

    def get_prediction(self):
        return self._aux_decoder(self._aux_neurons)

    def get_model_state_dict(self):
        return {"encoder": {key: value.clone() for key, value in self._aux_encoder.state_dict().items()},
                "decoder": {key: value.clone() for key, value in self._aux_decoder.state_dict().items()}}

    def load_model_state_dict(self, input_state_dict):
        self._aux_encoder.load_state_dict(input_state_dict["encoder"])
        self._aux_decoder.load_state_dict(input_state_dict["decoder"])

from lightning import Trainer

from src.modules.generic_module import GenericCNNModule
from src.modules.isola_module import IsolaDataModule
from src.train.trainer import BaseTrainer


class IsolaTrainer(BaseTrainer):
    def __init__(self, rand_sample_size):
        BaseTrainer.__init__(self)

        self._isola_data_module = IsolaDataModule(batch_size=self._train_batch_size,
                                                  num_workers=self._num_workers,
                                                  drop_last=False)

        self._cnn_module = GenericCNNModule(backbone_type=self._backbone,
                                            backbone_pretrained_path=self._backbone_weights_path,
                                            batch_size=self._train_batch_size,
                                            rand_sample_size=rand_sample_size)

    def train(self, run_num):
        trainer = Trainer(max_epochs=1, logger=False, enable_checkpointing=False)
        trainer.fit(self._cnn_module, self._isola_data_module)

        self._cnn_module.save_activations()

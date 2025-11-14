from lightning import Trainer

from src.modules.generic_module import GenericCNNModule, DistinctivenessModule
from src.modules.imagenet_module import ImagenetDataModule
from src.train.trainer import BaseTrainer


class ImagenetTrainer(BaseTrainer):
    def __init__(self, rand_sample_size):
        BaseTrainer.__init__(self)

        self._imagenet_data_module = ImagenetDataModule(train_dirpath=self._train_dirpath,
                                                        train_batch_size=self._train_batch_size,
                                                        dataset_sampler=self.dataset_sampler,
                                                        num_workers=self._num_workers,
                                                        drop_last=False)

        self._cnn_module = GenericCNNModule(backbone_type=self._backbone,
                                            backbone_pretrained_path=self._backbone_weights_path,
                                            batch_size=self._train_batch_size,
                                            rand_sample_size=rand_sample_size)

    def train(self, run_num):
        trainer = Trainer(max_epochs=1, logger=False, enable_checkpointing=False)
        trainer.fit(self._cnn_module, self._imagenet_data_module)
        
        self._cnn_module.save_activations()


class ImagenetDistinctivenessTrainer(BaseTrainer):
    def __init__(self):
        BaseTrainer.__init__(self)

        self._imagenet_data_module = ImagenetDataModule(train_dirpath=self._train_dirpath,
                                                        val_dirpath=self._val_dirpath,
                                                        train_batch_size=self._train_batch_size,
                                                        val_batch_size=self._val_batch_size,
                                                        dataset_sampler=self.dataset_sampler,
                                                        num_workers=self._num_workers,
                                                        drop_last=False)

        self._distinctiveness_module = DistinctivenessModule(backbone_type=self._backbone,
                                                             backbone_pretrained_path=self._backbone_weights_path,
                                                             batch_size=self._train_batch_size)

    def train(self, run_num):
        trainer = Trainer(max_epochs=1, logger=False, enable_checkpointing=False, check_val_every_n_epoch=1)
        trainer.fit(self._distinctiveness_module, self._imagenet_data_module)

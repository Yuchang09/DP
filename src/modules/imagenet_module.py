from lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision.transforms import transforms, InterpolationMode

from src.modules.generic_module import CustomImageFolder


class ImagenetDataModule(LightningDataModule):
    def __init__(self, train_dirpath, val_dirpath=None, train_batch_size=64, val_batch_size=64,
                 dataset_sampler=None, num_workers=8, drop_last=True):
        super().__init__()

        self._train_dataset_dirpath = train_dirpath
        self._val_dataset_dirpath = val_dirpath

        self._train_batch_size = train_batch_size
        self._val_batch_size = val_batch_size

        self._dataset_sampler = dataset_sampler
        self._num_workers = num_workers
        self._drop_last = drop_last

        self._transforms = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def train_dataloader(self):
        self._dataset_sampler(self._train_dataset_dirpath)

        img_folder_dataset = CustomImageFolder(self._train_dataset_dirpath, transform=self._transforms)

        return DataLoader(img_folder_dataset, batch_size=self._train_batch_size, num_workers=self._num_workers,
                          shuffle=True, drop_last=self._drop_last, persistent_workers=True)

    def val_dataloader(self):
        if not self._val_dataset_dirpath:
            return None

        img_folder_dataset = CustomImageFolder(self._val_dataset_dirpath, transform=self._transforms)

        return DataLoader(img_folder_dataset, batch_size=self._val_batch_size, num_workers=self._num_workers,
                          shuffle=False, drop_last=False, persistent_workers=True)

    def test_dataloader(self):
        img_folder_dataset = CustomImageFolder(self._train_dataset_dirpath, transform=self._transforms)

        return DataLoader(img_folder_dataset, batch_size=self._train_batch_size, num_workers=self._num_workers,
                          shuffle=False, drop_last=False, persistent_workers=True)

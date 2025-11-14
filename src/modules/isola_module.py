import numpy as np

from lightning import LightningDataModule
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms, InterpolationMode

from utils.file_utils import FileUtils
from utils.img_utils import ImgUtils
from utils.path_utils import PathUtils


class IsolaDataType:
    IMG_TARGET = "target"
    IMG_FILLER = "filler"


class IsolaDataSet(Dataset):
    def __init__(self, img_mat_filepath, transform=None):
        self.img_mat_filepath = img_mat_filepath
        self.transform = transform

        self._isola_img_list = np.array([])

        self._isola_load_images()

    def _isola_load_images(self):
        isola_mat_data = FileUtils.read_mat_file(self.img_mat_filepath)
        self._isola_img_list = isola_mat_data['img']

    def __len__(self):
        return self._isola_img_list.shape[-1]

    def __getitem__(self, img_index):
        pil_img = ImgUtils.get_pil_img_from_array(self._isola_img_list[:, :, :, img_index])
        if self.transform:
            pil_img = self.transform(pil_img)
        return pil_img, 0, img_index


class IsolaDataModule(LightningDataModule):
    def __init__(self, isola_data_type=IsolaDataType.IMG_TARGET, batch_size=64, num_workers=8, drop_last=True):
        super().__init__()

        self._isola_data_type = isola_data_type
        self._isola_dataset = None

        self._batch_size = batch_size
        self._num_workers = num_workers
        self._drop_last = drop_last

        self._transforms = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _get_img_mat_filepath(self):
        isola_img_dirpath = PathUtils.join(PathUtils.get_library_dir_path(), "isola", "img_data")
        if self._isola_data_type == IsolaDataType.IMG_TARGET:
            return PathUtils.join(isola_img_dirpath, "target_images.mat")
        return PathUtils.join(isola_img_dirpath, "filler_images.mat")

    def prepare_data(self):
        self._isola_dataset = IsolaDataSet(self._get_img_mat_filepath(), transform=self._transforms)

    def train_dataloader(self):
        return DataLoader(self._isola_dataset, batch_size=self._batch_size, num_workers=self._num_workers,
                          shuffle=True, drop_last=self._drop_last, persistent_workers=True)

    def test_dataloader(self):
        return DataLoader(self._isola_dataset, batch_size=self._batch_size, num_workers=self._num_workers,
                          shuffle=False, drop_last=False, persistent_workers=True)

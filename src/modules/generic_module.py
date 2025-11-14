import multiprocessing
import numpy as np
import time
import torch

from itertools import repeat

from lightning import LightningModule
from torchvision.datasets import ImageFolder

from src.networks.alexnet import AlexNet
from src.networks.resnet import ResNet
from src.networks.vgg import VGG
from utils.compute_utils import ComputeUtils
from utils.config_utils import DOPTrainDatasetType
from utils.file_utils import FileUtils
from utils.img_utils import ImgUtils
from utils.msg_utils import Msg
from utils.path_utils import PathUtils
from utils.torch_utils import BackboneModelType


class CustomImageFolder(ImageFolder):
    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target, path


class DatasetComparator:
    @staticmethod
    def _get_images_hash_list(img_paths_list):
        cores = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cores, initializer=np.random.seed(int(time.time())))
        image_hashes = pool.starmap(ImgUtils.get_img_hash, zip(img_paths_list))
        pool.close()
        pool.join()
        return image_hashes

    @staticmethod
    def compare(src_dirpath, dst_dirpath):
        src_img_paths_list = FileUtils.get_files_in_directory(src_dirpath, is_recursive=True)
        dst_img_paths_list = FileUtils.get_files_in_directory(dst_dirpath, is_recursive=True)

        src_hash_list = DatasetComparator._get_images_hash_list(src_img_paths_list)
        dst_hash_list = DatasetComparator._get_images_hash_list(dst_img_paths_list)

        src_hash_dict = dict(zip(src_img_paths_list, src_hash_list))
        dst_hash_dict = dict(zip(dst_img_paths_list, dst_hash_list))

        identical_images_list = []
        for src_path, src_hash in src_hash_dict.items():
            for dst_path, dst_hash in dst_hash_dict.items():
                if src_hash and src_hash == dst_hash:
                    identical_images_list.append((src_path, dst_path))
        return identical_images_list


class DatasetSampler:
    @staticmethod
    def _img_exists(input_img_path):
        root_dirpath = PathUtils.get_wustl_dataset_dirpath(DOPTrainDatasetType.IMAGENET)
        for img_path in FileUtils.get_files_in_directory(root_dirpath, is_recursive=True):
            img_as_np1 = ImgUtils.get_img_as_np_array(input_img_path)
            img_as_np2 = ImgUtils.get_img_as_np_array(img_path)
            if ImgUtils.get_img_similarity_score(img_as_np1, img_as_np2) < 100:
                return True
        return False

    @staticmethod
    def sample(class_dirpath, out_dirpath, img_per_class):
        class_dirname = FileUtils.get_file_basename(class_dirpath, is_attached=True)
        out_class_dirpath = PathUtils.join(out_dirpath, class_dirname)
        FileUtils.create_dir(out_class_dirpath, do_force_create=True)

        img_dir_list = FileUtils.get_files_in_directory(class_dirpath)
        np.random.shuffle(img_dir_list)

        img_copied = 0
        for img_path in img_dir_list:
            if img_copied >= img_per_class:
                break

            FileUtils.copy_file(img_path, out_class_dirpath)
            img_copied += 1

    @staticmethod
    def uniform_sampler(src_dirpath, out_dirpath, img_per_class):
        if src_dirpath == out_dirpath:
            return

        class_dirpath_list = FileUtils.get_dir_list_in_directory(src_dirpath)

        wustl_classes_filename = PathUtils.join(PathUtils.get_lib_wustl_dir_path(), "wustl_imagenet_classes.csv")
        wustl_classes_list = [x[0] for x in FileUtils.read_csv_file(wustl_classes_filename)]
        class_dirpath_list = [x for x in class_dirpath_list if FileUtils.get_file_basename(x)[0] in wustl_classes_list]

        cores = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(processes=cores, initializer=np.random.seed(int(time.time())))
        pool.starmap(DatasetSampler.sample, zip(class_dirpath_list, repeat(out_dirpath), repeat(img_per_class)))
        pool.close()
        pool.join()


class GenericCNNModule(LightningModule):
    def __init__(self, backbone_type, backbone_pretrained_path, batch_size, rand_sample_size):
        super().__init__()

        self._batch_size = batch_size
        self._rand_sample_size = rand_sample_size

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._backbone = self._load_backbone_model(backbone_type, backbone_pretrained_path)
        self._backbone.to(self._device)
        self._backbone.eval()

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

    @staticmethod
    def _get_predicted_imagenet_classes_list(predicted_ids_list):
        imagenet_map_filepath = PathUtils.join(PathUtils.get_library_dir_path(), "imagenet_class_map.json")
        imagenet_classes_list = FileUtils.read_json_file(imagenet_map_filepath)
        return [[imagenet_classes_list[str(j.item())] for j in i] for i in predicted_ids_list]

    def configure_optimizers(self):
        return None

    def forward(self, x):
        _, _, _ = self._update_latents(x, mode='val')
        predicted = self._dop_model.get_prediction()
        return predicted

    def training_step(self, batch_input, batch_idx):
        batch_img_data, batch_img_class_id, filepath = batch_input

        with torch.no_grad():
            outputs = self._backbone(batch_img_data)
            _, predicted_indices = torch.topk(outputs, k=5, dim=1)

        for layer_num, layer_name in enumerate(self._backbone.get_layer_names_list(), 1):
            if not layer_num == 7:
                continue
            backbone_output = self._backbone.get_output_by_layer_num(layer_num)
            backbone_output = backbone_output.view(backbone_output.size(0), -1)

            dop_out = backbone_output.cpu().numpy()
            dop_ids = batch_img_class_id.cpu().numpy()

            within_class_cor_list = []
            between_class_cor_list = []

            for index1, index2 in ComputeUtils.get_unique_combinations(dop_out, 2):
                out1, out2 = dop_out[index1], dop_out[index2]
                corr = ComputeUtils.compute_pearson_cor(out1, out2)[0]

                if dop_ids[index1] == dop_ids[index2]:
                    within_class_cor_list.append(corr)
                else:
                    between_class_cor_list.append(corr)

            avg_within = ComputeUtils.compute_mean(within_class_cor_list)
            avg_between = ComputeUtils.compute_mean(between_class_cor_list)
            diff = avg_within - avg_between
            print(f"Layer Number {layer_num}: {filepath[0]}: {avg_within} - {avg_between} = {diff}")

        #     sampled_indices = torch.rand(*backbone_output.shape, device=self.device).argsort(-1)
        #     sampled_backbone_output = torch.gather(backbone_output, -1, sampled_indices)
        #     sampled_backbone_output = sampled_backbone_output[:, :self._rand_sample_size]
        #
        #     out_filepath = PathUtils.create_path(PathUtils.get_out_dir_path(), f"imagenet_out_{layer_num}.csv")
        #
        #     if not FileUtils.check_is_file(out_filepath):
        #         FileUtils.create_file(out_filepath)
        #
        #     FileUtils.write_row_to_file(out_filepath, [np.mean(sampled_backbone_output.cpu().tolist())])

    def save_activations(self):
        for layer_num, _ in enumerate(self._backbone.get_layer_names_list(), 1):
            out_filepath = PathUtils.join(PathUtils.get_out_dir_path(), f"imagenet_out_{layer_num}.csv")
            act_array = np.asarray(FileUtils.read_csv_file(out_filepath), dtype=float)
            print(f"Layer Number {layer_num}: {np.mean(act_array)}")

            FileUtils.delete_file(out_filepath)


class DistinctivenessModule(LightningModule):
    def __init__(self, backbone_type, backbone_pretrained_path, batch_size):
        super().__init__()

        self._batch_size = batch_size

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self._backbone = self._load_backbone_model(backbone_type, backbone_pretrained_path)
        self._backbone.to(self._device)
        self._backbone.eval()

        self._out_top1_filepath = PathUtils.join(PathUtils.get_out_dir_path(), f"imagenet_dist_top1.csv")
        if not FileUtils.check_is_file(self._out_top1_filepath):
            FileUtils.create_file(self._out_top1_filepath)

        self._out_top5_filepath = PathUtils.join(PathUtils.get_out_dir_path(), f"imagenet_dist_top5.csv")
        if not FileUtils.check_is_file(self._out_top5_filepath):
            FileUtils.create_file(self._out_top5_filepath)

        self._avg_activations_by_layer = {}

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

    def configure_optimizers(self):
        return None

    def forward(self, x):
        _, _, _ = self._update_latents(x, mode='val')
        predicted = self._dop_model.get_prediction()
        return predicted

    def training_step(self, batch_input, batch_idx):
        batch_img_data, batch_img_class_id, _ = batch_input

        with torch.no_grad():
            self._backbone(batch_img_data)

            for layer_num, layer_name in enumerate(self._backbone.get_layer_names_list(), 1):
                if layer_num not in self._avg_activations_by_layer:
                    self._avg_activations_by_layer[layer_num] = {}

                activations = self._backbone.get_output_by_layer_num(layer_num)
                activations = activations.view(activations.size(0), -1)

                for activation, class_id in zip(activations, batch_img_class_id):
                    class_id = class_id.item()

                    if class_id not in self._avg_activations_by_layer[layer_num]:
                        self._avg_activations_by_layer[layer_num][class_id] = {'sum': torch.zeros_like(activation),
                                                                               'count': 0}

                    self._avg_activations_by_layer[layer_num][class_id]['sum'] += activation
                    self._avg_activations_by_layer[layer_num][class_id]['count'] += 1

    def on_validation_epoch_start(self):
        if not self._avg_activations_by_layer:
            return

        for layer_num, class_dict in self._avg_activations_by_layer.items():
            for class_id in list(class_dict.keys()):
                avg_activation = class_dict[class_id]['sum'] / class_dict[class_id]['count']
                class_dict[class_id] = avg_activation

    def validation_step(self, batch_input, batch_idx):
        if not self._avg_activations_by_layer:
            return

        img_data, _, img_filepath = batch_input
        with torch.no_grad():
            output = self._backbone(img_data)

            probabilities = torch.nn.functional.softmax(output[0], dim=0)
            top5_prob, top5_class_ids_torch = torch.topk(probabilities, 5)
            t5_class_ids = [int(idx.item()) for idx in top5_class_ids_torch]

            for layer_num, layer_name in enumerate(self._backbone.get_layer_names_list(), 1):
                activations = self._backbone.get_output_by_layer_num(layer_num)
                activations = activations.view(activations.size(0), -1)

                t1 = torch.linalg.vector_norm(activations[0] - self._avg_activations_by_layer[layer_num][t5_class_ids[0]])
                FileUtils.write_row_to_file(self._out_top1_filepath, [layer_num, img_filepath[0], t1.item()])

                t5 = 0.0
                for i in t5_class_ids:
                    t5 += torch.linalg.vector_norm(activations[0] - self._avg_activations_by_layer[layer_num][i])
                t5 /= len(t5_class_ids)
                FileUtils.write_row_to_file(self._out_top5_filepath, [layer_num, img_filepath[0], t5.item()])

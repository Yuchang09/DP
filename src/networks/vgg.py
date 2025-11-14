import torch
import torchvision.models.vgg as vgg

from collections import OrderedDict
from enum import Enum
from torchvision.models import VGG16_Weights
from torchvision.models.vgg import make_layers, cfgs

from utils.torch_utils import BackboneModel


class VGGLayerNames(Enum):
    MP1 = 1
    MP2 = 2
    MP3 = 3
    MP4 = 4
    MP5 = 5
    FC1 = 6
    FC2 = 7


class VGG(vgg.VGG, BackboneModel):
    def __init__(self, features, num_classes=1000, init_weights=True):
        vgg.VGG.__init__(self, features, num_classes, init_weights)
        BackboneModel.__init__(self)

        self.hook_map = OrderedDict([
            (VGGLayerNames.MP1.name, ["features", 3]),
            (VGGLayerNames.MP2.name, ["features", 8]),
            (VGGLayerNames.MP3.name, ["features", 15]),
            (VGGLayerNames.MP4.name, ["features", 22]),
            (VGGLayerNames.MP5.name, ["features", 29]),
            (VGGLayerNames.FC1.name, ["classifier", 1]),
            (VGGLayerNames.FC2.name, ["classifier", 4]),
        ])

        for region in self.hook_map:
            hook_loc = self.hook_map[region]
            layer = getattr(self, hook_loc[0])
            if len(hook_loc) == 2:
                layer = layer[hook_loc[1]]
            layer.register_forward_hook(self._layer_hook.save_activation(region))

    @staticmethod
    def get_layer_names_list():
        return [layer.name for layer in VGGLayerNames]

    def get_output_by_layer_num(self, layer_num):
        return self.get_layer_wise_output_dict()[VGGLayerNames(layer_num).name]

    @staticmethod
    def get_model(model_pth_filepath=None, num_classes=1000):
        model = VGG(make_layers(cfgs["D"], batch_norm=False), num_classes=num_classes, init_weights=False)

        if model_pth_filepath is None:
            model.load_state_dict(VGG16_Weights.verify("IMAGENET1K_V1").get_state_dict())
        else:
            model.load_state_dict(torch.load(model_pth_filepath))

        return model


if __name__ == '__main__':
    pass

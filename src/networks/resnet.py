import torch
import torchvision.models.resnet as resnet


from collections import OrderedDict
from enum import Enum
from torchvision.models import ResNet50_Weights
from torchvision.models.resnet import Bottleneck

from utils.torch_utils import BackboneModel


class ResnetLayerNames(Enum):
    B1U3 = 1
    B2U4 = 2
    B3U6 = 3
    B4U1 = 4
    B4U2 = 5
    B4U3 = 6
    POOL = 7


class ResNet(resnet.ResNet, BackboneModel):

    LAYER_NAMES = [
        "B1U1", "B1U2", "B1U3",
        "B2U1", "B2U2", "B2U3", "B2U4",
        "B3U1", "B3U2", "B3U3", "B3U4", "B3U5", "B3U6",
        "B4U1", "B4U2",
        "TCL", "POOL"
    ]

    def __init__(self, block, layers, num_classes):
        resnet.ResNet.__init__(self, block, layers, num_classes)
        BackboneModel.__init__(self)

        self.hook_map = OrderedDict([
            (ResnetLayerNames.B1U3.name, ["layer1", 2]),
            (ResnetLayerNames.B2U4.name, ["layer2", 3]),
            (ResnetLayerNames.B3U6.name, ["layer3", 5]),
            (ResnetLayerNames.B4U1.name, ["layer4", 0]),
            (ResnetLayerNames.B4U2.name, ["layer4", 1]),
            (ResnetLayerNames.B4U3.name, ["layer4", 2]),
            (ResnetLayerNames.POOL.name, ["avgpool"]),
        ])

        for region in self.hook_map:
            hook_loc = self.hook_map[region]
            layer = getattr(self, hook_loc[0])
            if len(hook_loc) == 2:
                layer = layer[hook_loc[1]]
            layer.register_forward_hook(self._layer_hook.save_activation(region))

    @staticmethod
    def get_layer_names_list():
        return [layer.name for layer in ResnetLayerNames]

    def get_output_by_layer_num(self, layer_num):
        return self.get_layer_wise_output_dict()[ResnetLayerNames(layer_num).name]

    @staticmethod
    def get_model(model_pth_filepath=None, num_classes=1000):
        model = ResNet(Bottleneck, [3, 4, 6, 3], num_classes)

        if model_pth_filepath is None:
            model.load_state_dict(ResNet50_Weights.verify("IMAGENET1K_V2").get_state_dict())
        else:
            model.load_state_dict(torch.load(model_pth_filepath))

        return model

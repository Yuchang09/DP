import torch

from collections import OrderedDict
from enum import Enum
from torchvision.models import AlexNet_Weights
from torchvision.models.alexnet import AlexNet as TVAlexNet

from utils.torch_utils import BackboneModel


class AlexNetLayerNames(Enum):
    C1 = 1
    C2 = 2
    C3 = 3
    C4 = 4
    TCL = 5
    FC1 = 6
    FC2 = 7
    FC3 = 8


class AlexNet(TVAlexNet, BackboneModel):

    LAYER_NAMES = ['C1', 'C2', 'C3', 'C4', 'TCL', 'FC1', 'FC2', 'FC3']

    def __init__(self, num_classes, **kwargs):
        TVAlexNet.__init__(self, num_classes, **kwargs)
        BackboneModel.__init__(self)

        self.hook_map = OrderedDict([
            (AlexNetLayerNames.C1.name, ["features", 0]),
            (AlexNetLayerNames.C2.name, ["features", 3]),
            (AlexNetLayerNames.C3.name, ["features", 6]),
            (AlexNetLayerNames.C4.name, ["features", 8]),
            (AlexNetLayerNames.TCL.name, ["features", 10]),
            (AlexNetLayerNames.FC1.name, ["classifier", 1]),
            (AlexNetLayerNames.FC2.name, ["classifier", 4]),
            (AlexNetLayerNames.FC3.name, ["classifier", 6]),
        ])

        for region in self.hook_map:
            hook_loc = self.hook_map[region]
            layer = getattr(self, hook_loc[0])
            if len(hook_loc) == 2:
                layer = layer[hook_loc[1]]
            layer.register_forward_hook(self._layer_hook.save_activation(region))

    @staticmethod
    def get_layer_names_list():
        return [layer.name for layer in AlexNetLayerNames]

    def get_output_by_layer_num(self, layer_num):
        return self.get_layer_wise_output_dict()[AlexNetLayerNames(layer_num).name]

    @staticmethod
    def get_model(model_pth_filepath=None, num_classes=1000):
        model = AlexNet(num_classes)

        if model_pth_filepath is None:
            model.load_state_dict(AlexNet_Weights.verify("IMAGENET1K_V1").get_state_dict())
        else:
            model.load_state_dict(torch.load(model_pth_filepath))

        return model

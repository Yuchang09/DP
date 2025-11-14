from collections import OrderedDict


class BackboneModelType:
    ALEXNET = "alexnet"
    RESNET = "resnet"
    VGG = "vgg"


class LayerHooks:
    # stores the hooked layers
    # Source 1: https://towardsdatascience.com/the-one-pytorch-trick-which-you-should-know-2d5e9c1da2ca
    # Source 2: https://discuss.pytorch.org/t/extracting-stats-from-activated-layers-training/45880/2
    def __init__(self):
        self.layer_name_to_output_dict = OrderedDict()

    def save_activation(self, name):
        def hook(module, module_in, module_out):
            self.layer_name_to_output_dict.update({name: module_out})
        return hook

    def get_layer_wise_output_dict(self):
        return self.layer_name_to_output_dict


class BackboneModel:
    def __init__(self):
        self._layer_hook = LayerHooks()

    @staticmethod
    def get_layer_names_list():
        pass

    def get_layer_wise_output_dict(self):
        return self._layer_hook.get_layer_wise_output_dict()

    def get_output_by_layer_num(self, layer_num):
        pass

    @staticmethod
    def get_model(model_pth_filepath, num_classes):
        """
        :param model_pth_filepath   : .pth file path or None
        :param num_classes          : total number of classes to be considered
        :return:
        """
        pass


if __name__ == '__main__':
    pass

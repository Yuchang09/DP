from enum import Enum

from utils.compute_utils import ComputeUtils
from utils.config_utils import DOPTrainDatasetType
from utils.file_utils import FileUtils
from utils.msg_utils import Msg
from utils.path_utils import PathUtils


class WUSTLImageDataset:
    @staticmethod
    def get_img_class_from_filepath(img_filepath):
        return FileUtils.get_file_basename(img_filepath)[0].split("-")[0]

    @staticmethod
    def restructure_directory():
        dataset_dirpath = PathUtils.get_wustl_dataset_dirpath(DOPTrainDatasetType.COCO)

        img_class_to_filename_dict = {}

        img_filenames_list = FileUtils.get_files_in_directory(dataset_dirpath)
        for img_filepath in img_filenames_list:
            img_class = WUSTLImageDataset.get_img_class_from_filepath(img_filepath)
            if img_class not in img_class_to_filename_dict:
                img_class_to_filename_dict[img_class] = []

            img_class_to_filename_dict[img_class].append(img_filepath)

        for img_class, img_filepath_list in img_class_to_filename_dict.items():
            class_dirpath = PathUtils.join(dataset_dirpath, img_class)
            FileUtils.create_dir(class_dirpath, do_force_create=True)

            for img_filepath in img_filepath_list:
                FileUtils.copy_file(img_filepath, class_dirpath)


class WUSTLBrainRegion(Enum):
    LA = 'LEFT_AMYGDALA'
    RA = 'RIGHT_AMYGDALA'
    LH = 'LEFT_HIPPOCAMPUS'
    LAH = 'LEFT_ANTERIOR_HIPPOCAMPUS'
    RAH = 'RIGHT_ANTERIOR_HIPPOCAMPUS'
    LPH = 'LEFT_POSTERIOR_HIPPOCAMPUS'
    RPH = 'RIGHT_POSTERIOR_HIPPOCAMPUS'
    LACC = 'LEFT_ANTERIOR_CINGULATE_CORTEX'
    LPFC = 'LEFT_PREFRONTAL_CORTEX'

    @staticmethod
    def get_amygdala_br_list():
        return [WUSTLBrainRegion.LA, WUSTLBrainRegion.RA]

    @staticmethod
    def get_hippocampus_br_list():
        return [WUSTLBrainRegion.LAH,
                WUSTLBrainRegion.RAH,
                WUSTLBrainRegion.LPH,
                WUSTLBrainRegion.RPH]

    @staticmethod
    def get_br_list():
        return [WUSTLBrainRegion.LA,
                WUSTLBrainRegion.LAH,
                WUSTLBrainRegion.LPH,
                WUSTLBrainRegion.RA,
                WUSTLBrainRegion.RAH,
                WUSTLBrainRegion.RPH]

    @staticmethod
    def is_amygdala(br):
        return br in WUSTLBrainRegion.get_amygdala_br_list()

    @staticmethod
    def is_hippocampus(br):
        return br in WUSTLBrainRegion.get_hippocampus_br_list()


class WUSTLNeuronData:
    def __init__(self, neuron_id, brain_region):
        """
        All data pertaining to a single neuron

        :param neuron_id    : Int, unique identifier for neuron
        :param brain_region : WUSTLBrainRegion, brain region for neuron
        """

        self._neuron_id = neuron_id
        self._brain_region = brain_region

        self._is_keep = False
        self._is_valid = False

    def __eq__(self, other):
        return self._neuron_id == other.get_neuron_id() and self._brain_region == other.get_brain_region()

    def set_is_keep(self, is_keep):
        self._is_keep = is_keep

    def set_is_valid(self, is_valid):
        self._is_valid = is_valid

    def get_neuron_id(self):
        return self._neuron_id

    def get_brain_region(self):
        return self._brain_region

    def is_keep(self):
        return self._is_keep

    def is_valid(self):
        return self._is_valid


class WUSTLImgData:
    def __init__(self, img_name, img_index):
        """
        ImageData: Class to represent an image in the dataset

        :param img_name     : absolute image path but without the base path
        :param img_index    : index of the image in the dataset
        """

        self._img_name = img_name
        self._img_index = img_index

    def __eq__(self, other):
        return self._img_name == other.get_img_name()

    def get_img_name(self):
        return self._img_name

    def get_img_index(self):
        return self._img_index


class WUSTLFRType:
    COUNT_ALL = 'countAll'
    COUNT_ALL_EARLY = 'countAllEarly'
    COUNT_ALL_LATE = 'countAllLate'
    COUNT_BASELINE = 'countBaseline'
    COUNT_ENTIRE_TRIAL = 'countEntireTrial'
    MEAN_OVERALL_FR = 'meanOveralFR'
    PSTH_DATA = 'PSTH'


class WUSTLFRData:
    def __init__(self, neuron_data: WUSTLNeuronData, img_data: WUSTLImgData):
        self._neuron_data = neuron_data
        self._img_data = img_data
        self._fr_data_type_to_fr_data_dict = {}

    def get_neuron_data(self):
        return self._neuron_data

    def get_img_data(self):
        return self._img_data

    def get_fr_data(self, fr_data_type):
        return self._fr_data_type_to_fr_data_dict[fr_data_type]

    def add_fr_data(self, fr_data, fr_data_type=WUSTLFRType.COUNT_ALL):
        self._fr_data_type_to_fr_data_dict[fr_data_type] = fr_data


class WUSTLData:
    def __init__(self, image_dataset_enum):
        """
        self.image_dataset : an :py:class:`WUSTLImgDataset` enum
        """
        self._image_dataset_enum = image_dataset_enum

        self._neuron_data_dict = {}
        self._img_name_to_img_data_dict = {}
        self._n_id_to_fr_data_list_dict = {}

        self._load_fr_data_dict()
        self._check_fr_data_validity()

    @staticmethod
    def _extract_img_list_from_mat(mat_data_as_np_list):
        img_list = mat_data_as_np_list['vImg'].squeeze()
        img_list = list(map(lambda x: ComputeUtils.flatten_list(x.tolist()), img_list))
        return [img_data[0][0] for img_data in img_list]

    @staticmethod
    def _extract_neuron_frs_from_mat(mat_data_as_np_list, fr_data_field):
        neuron_to_img_list = mat_data_as_np_list['FR_sort'][fr_data_field].squeeze()

        if fr_data_field == WUSTLFRType.PSTH_DATA:
            return_list = []
            for fr_list in neuron_to_img_list:
                return_list.append(list(map(lambda x: ComputeUtils.flatten_list(x.tolist()), fr_list)))
            neuron_to_img_list = return_list[:]
        else:
            neuron_to_img_list = list(map(lambda x: ComputeUtils.flatten_list(x.tolist()), neuron_to_img_list))

        return neuron_to_img_list

    @staticmethod
    def _extract_neuron_brain_regions_from_mat(mat_data_as_np_list):
        return_list = []

        neuron_to_brain_region_list = mat_data_as_np_list['areaCell'].squeeze()
        neuron_to_brain_region_list = list(map(lambda x: str(x[0]), neuron_to_brain_region_list))

        for element in neuron_to_brain_region_list:
            if element == WUSTLBrainRegion.LA.name:
                return_list.append(WUSTLBrainRegion.LA)
            elif element == WUSTLBrainRegion.RA.name:
                return_list.append(WUSTLBrainRegion.RA)
            elif element == WUSTLBrainRegion.LH.name:
                return_list.append(WUSTLBrainRegion.LH)
            elif element == WUSTLBrainRegion.LAH.name:
                return_list.append(WUSTLBrainRegion.LAH)
            elif element == WUSTLBrainRegion.RAH.name:
                return_list.append(WUSTLBrainRegion.RAH)
            elif element == WUSTLBrainRegion.LPH.name:
                return_list.append(WUSTLBrainRegion.LPH)
            elif element == WUSTLBrainRegion.RPH.name:
                return_list.append(WUSTLBrainRegion.RPH)
            elif element == WUSTLBrainRegion.LACC.name:
                return_list.append(WUSTLBrainRegion.LACC)
            elif element == WUSTLBrainRegion.LPFC.name:
                return_list.append(WUSTLBrainRegion.LPFC)
            else:
                Msg.print_error("Brain Region not found")
                assert False

        return return_list

    @staticmethod
    def _extract_keep_neuron_ids_from_mat(mat_data_as_np_list):
        keep_ids_list = mat_data_as_np_list['vKeep'].squeeze()
        keep_ids_list = [x - 1 for x in keep_ids_list]
        return keep_ids_list

    @staticmethod
    def _extract_img_name_from_mat(mat_data_as_np_list):
        image_list = mat_data_as_np_list['vImg'].squeeze()
        return image_list

    def _load_fr_data_dict(self):
        mat_filename = "fr_" + self._image_dataset_enum.value + ".mat"
        mat_filepath = PathUtils.join(PathUtils.get_lib_wustl_dir_path(), mat_filename)
        mat_data_as_np_list = FileUtils.read_mat_file(mat_filepath)

        img_names_list = self._extract_img_list_from_mat(mat_data_as_np_list)

        count_all_fr_list = self._extract_neuron_frs_from_mat(mat_data_as_np_list, WUSTLFRType.COUNT_ALL)
        count_all_early_fr_list = self._extract_neuron_frs_from_mat(mat_data_as_np_list, WUSTLFRType.COUNT_ALL_EARLY)
        count_all_late_fr_list = self._extract_neuron_frs_from_mat(mat_data_as_np_list, WUSTLFRType.COUNT_ALL_LATE)
        psth_fr_list = self._extract_neuron_frs_from_mat(mat_data_as_np_list, WUSTLFRType.PSTH_DATA)

        neuron_brain_region_list = self._extract_neuron_brain_regions_from_mat(mat_data_as_np_list)
        neuron_keep_ids_list = self._extract_keep_neuron_ids_from_mat(mat_data_as_np_list)

        for img_index, img_name in enumerate(img_names_list):
            img_data = WUSTLImgData(img_name=img_name, img_index=img_index)
            self._img_name_to_img_data_dict[img_name] = img_data

        for n_id, n_br in enumerate(neuron_brain_region_list):
            neuron = WUSTLNeuronData(n_id, n_br)
            if n_id in neuron_keep_ids_list:
                neuron.set_is_keep(True)

            if n_id not in self._neuron_data_dict:
                self._neuron_data_dict[n_id] = neuron

        for n_id in range(len(neuron_brain_region_list)):
            if n_id not in self._n_id_to_fr_data_list_dict:
                self._n_id_to_fr_data_list_dict[n_id] = []

            for img_index, img_name in enumerate(img_names_list):
                fr_data = WUSTLFRData(self._neuron_data_dict[n_id], self._img_name_to_img_data_dict[img_name])
                fr_data.add_fr_data(count_all_fr_list[n_id][img_index], WUSTLFRType.COUNT_ALL)
                fr_data.add_fr_data(count_all_early_fr_list[n_id][img_index], WUSTLFRType.COUNT_ALL_EARLY)
                fr_data.add_fr_data(count_all_late_fr_list[n_id][img_index], WUSTLFRType.COUNT_ALL_LATE)
                fr_data.add_fr_data(psth_fr_list[n_id][img_index], WUSTLFRType.PSTH_DATA)
                self._n_id_to_fr_data_list_dict[n_id].append(fr_data)

    def _check_fr_data_validity(self):
        """
        Note: any change made here will also reflect in attributes of class WUSTLFRData
        """
        for n_id, fr_data_list in self._n_id_to_fr_data_list_dict.items():
            fr_list = self.get_frs_list_by_neuron_id(n_id, WUSTLFRType.COUNT_ALL)
            if sum(fr_list) > 0:
                self._neuron_data_dict[n_id].set_is_valid(True)

    def get_img_names_list(self):
        return list(self._img_name_to_img_data_dict.keys())

    def get_neuron_ids_list(self, do_keep_filter, do_valid_filter):
        neuron_ids_list = []

        for neuron_id, neuron_data in self._neuron_data_dict.items():
            if do_keep_filter and not neuron_data.is_keep():
                continue

            if do_valid_filter and not neuron_data.is_valid():
                continue

            neuron_ids_list.append(neuron_id)

        return neuron_ids_list

    def get_frs_list_by_neuron_id(self, neuron_id, wustl_fr_type=WUSTLFRType.COUNT_ALL):
        fr_data_list = self._n_id_to_fr_data_list_dict[neuron_id]

        return_fr_list = []
        for fr_data in fr_data_list:
            return_fr_list.append(fr_data.get_fr_data(wustl_fr_type))

        return return_fr_list

    def get_frs_list_by_time(self, time):
        return_fr_list = []  # (neurons x images) for the given timeframe

        for neuron_id in self._n_id_to_fr_data_list_dict.keys():
            psth_data = [data[time] for data in self.get_frs_list_by_neuron_id(neuron_id, WUSTLFRType.PSTH_DATA)]
            return_fr_list.append(ComputeUtils.replace_nans(psth_data, 0))

        return return_fr_list

    def get_frs_data_by_img_name(self, img_name, wustl_fr_type=WUSTLFRType.COUNT_ALL, brain_region=None):
        img_id = self._img_name_to_img_data_dict[img_name].get_img_index()

        return_fr_list = []

        n_is_list = self._n_id_to_fr_data_list_dict.keys()
        if brain_region is not None:
            n_is_list = self.get_neuron_ids_in_brain_region(brain_region)

        for n_id in n_is_list:
            fr_data = self._n_id_to_fr_data_list_dict[n_id][img_id]
            return_fr_list.append(fr_data.get_fr_data(wustl_fr_type))

        return return_fr_list

    def get_frs_data_by_img_path(self, img_path, wustl_fr_type=WUSTLFRType.COUNT_ALL, brain_region=None):
        img_name = "/".join(img_path.split("/")[-2:]).lower()
        return self.get_frs_data_by_img_name(img_name, wustl_fr_type, brain_region)

    def get_neuron_ids_in_brain_region(self, brain_region, do_keep_filter=True, do_valid_filter=True):
        neuron_id_list = []

        query_brain_region_list = []

        if isinstance(brain_region, WUSTLBrainRegion):
            query_brain_region_list = [brain_region.value]
        elif isinstance(brain_region, list):
            for br in brain_region:
                if isinstance(br, WUSTLBrainRegion):
                    query_brain_region_list.append(br.value)
                else:
                    query_brain_region_list.append(br)

        neuron_ids_list = self.get_neuron_ids_list(do_keep_filter, do_valid_filter)

        for n_id in neuron_ids_list:
            neuron = self._neuron_data_dict[n_id]
            if neuron.get_brain_region().value in query_brain_region_list:
                neuron_id_list.append(neuron.get_neuron_id())

        return neuron_id_list

    def get_brain_region_from_neuron_id(self, neuron_id):
        return self._neuron_data_dict[neuron_id].get_brain_region()

    def is_brain_region_amygdala(self, neuron_id):
        return WUSTLBrainRegion.is_amygdala(self.get_brain_region_from_neuron_id(neuron_id))

    def is_brain_region_hippocampus(self, neuron_id):
        return WUSTLBrainRegion.is_hippocampus(self.get_brain_region_from_neuron_id(neuron_id))

import numpy as np
import pandas as pd
import pingouin as pg
import scipy.stats as stats

from collections.abc import MutableMapping
from itertools import chain, combinations

from sklearn.metrics import r2_score

from PIL import Image
from scipy.spatial.transform import Rotation
from scipy.stats import norm, f_oneway

from utils.msg_utils import Msg


class ComputeUtils:
    @staticmethod
    def flatten_dict(input_dict, parent_key='', separator='#'):
        items = []
        for key, value in input_dict.items():
            new_key = parent_key + separator + key if parent_key else key
            if isinstance(value, MutableMapping):
                items.extend(ComputeUtils.flatten_dict(value, new_key, separator=separator).items())
            else:
                items.append((new_key, value))
        return dict(items)

    @staticmethod
    def unflatten_dict(flat_dict, separator='#'):
        inflated_dict = {}
        for key, value in flat_dict.items():
            keys = key.split(separator)
            d = inflated_dict
            for part in keys[:-1]:
                d = d.setdefault(part, {})
            d[keys[-1]] = value
        return inflated_dict


    @staticmethod
    def get_sign(input_number):
        if input_number < 0:
            return -1
        return 1

    @staticmethod
    def is_close(float1, float2, threshold_decimal_places=2):
        """
        @param float1                   : the first number to compare
        @param float2                   : the second number to compare
        @param threshold_decimal_places : the number of positions after the decimal point beyond which values are same
        """
        return np.isclose([float1], [float2], atol=10 ** -threshold_decimal_places)[0]

    @staticmethod
    def get_euler_angles(quaternion, existing_quaternions_dict=None):
        """
        returns : an array of 3 numbers where --
                    First angle belongs to [-180, 180] degrees
                    Second angle belongs to [-90, 90] degrees
                    Third angle belongs to [-180, 180] degrees
        """
        if existing_quaternions_dict is None:
            existing_quaternions_dict = {}

        key = tuple(quaternion)
        if key in existing_quaternions_dict:
            return existing_quaternions_dict[key]

        if quaternion.count(quaternion[0]) == len(quaternion):
            return -1, -1, -1

        rot = Rotation.from_quat(quaternion)
        rot_euler = rot.as_euler('xyz', degrees=True)

        rot_euler = [round(angle, 2) for angle in rot_euler]

        existing_quaternions_dict[key] = rot_euler

        return rot_euler

    @staticmethod
    def get_unique_combinations(input_list, length_of_combinations):
        """
        returns a list of tuples where each tuple contains indices of length_of_combinations elements (=2 for a pair)
        """
        return combinations(range(len(input_list)), length_of_combinations)

    @staticmethod
    def sample_trunc_normal(mu, bound_min, bound_max, sigma=0.5):
        lower = (bound_min - mu) / sigma
        upper = (bound_max - mu) / sigma
        return stats.truncnorm.rvs(lower, upper, loc=mu, scale=sigma, size=1).tolist()[0]

    @staticmethod
    def sample_with_replacement(input_list, num_samples):
        return np.random.choice(input_list, num_samples, replace=True)

    @staticmethod
    def sample_without_replacement(input_list, num_samples):
        return np.random.choice(input_list, num_samples, replace=False)

    @staticmethod
    def zscore_list(input_list):
        return list(stats.zscore(input_list))

    @staticmethod
    def flatten_list(input_list):
        if not isinstance(input_list[0], list):
            return input_list

        out_list = list(chain.from_iterable(input_list))
        if isinstance(out_list[0], list):
            return ComputeUtils.flatten_list(out_list[0]) + ComputeUtils.flatten_list(out_list[1:])

        return out_list

    @staticmethod
    def replace_nans(input_list, replace_with):
        input_list = np.asarray(input_list)
        input_list[np.isnan(input_list)] = replace_with
        return input_list.tolist()

    @staticmethod
    def split_list(input_list, total_parts):
        return list(np.array_split(input_list, total_parts))

    @staticmethod
    def compute_l2_distance(list1, list2):
        return np.linalg.norm(np.array(list1) - np.array(list2))

    @staticmethod
    def compute_mean(input_list, axis=0):
        return np.mean(input_list, axis=axis)

    @staticmethod
    def compute_mse(input_list, axis=0):
        return np.mean(input_list ** 2, axis=axis)

    @staticmethod
    def compute_percentiles(input_list):
        return np.percentile(input_list, 2.5), np.percentile(input_list, 97.5)

    @staticmethod
    def compute_one_sampled_t_test(data, expected_population_mean=0.0):
        _, p_value = stats.ttest_1samp(data, expected_population_mean)
        return p_value <= 0.05, p_value

    @staticmethod
    def compute_paired_t_test(list1, list2, show_results=False):
        _, p_value = stats.ttest_rel(list1, list2)

        if show_results:
            if p_value <= 0.05:
                Msg.print_success_thin(str(p_value))
            else:
                Msg.print_error_thin(str(p_value))

        return p_value <= 0.05, p_value

    @staticmethod
    def compute_unpaired_t_test(list1, list2, show_results=False):
        _, p_value = stats.ttest_ind(list1, list2)

        if show_results:
            if p_value <= 0.05:
                Msg.print_success_thin(str(p_value))
            else:
                Msg.print_error_thin(str(p_value))

        return p_value <= 0.05, p_value

    @staticmethod
    def compute_partial_cor(x1_list, x2_list, y_list):
        """ returns the list [sample size, partial correlation, confidence interval, and p-value] """

        data = pd.DataFrame({'x1': x1_list, 'x2': x2_list, 'y': y_list})

        partial_corr12 = pg.partial_corr(data=data, x='x1', y='y', covar='x2').round(3)
        partial_corr21 = pg.partial_corr(data=data, x='x2', y='y', covar='x1').round(3)

        return partial_corr12.to_numpy()[0], partial_corr21.to_numpy()[0]

    @staticmethod
    def compute_pearson_cor(list1, list2):
        """
        :return: returns the correlation value and the corresponding p_value: (cor, p_value)
        """
        return stats.pearsonr(list1, list2)

    @staticmethod
    def compute_r2_cor(list1, list2):
        """
        :return: returns the r-squared correlation value
        """
        return r2_score(list1, list2)

    @staticmethod
    def compute_d_prime(total_hits, total_false_alarms, total_misses, total_correct_rejections):
        """
        :param total_hits : true positives
        :param total_false_alarms : false positives
        :param total_misses : false negatives
        :param total_correct_rejections : true negatives
        """

        half_hit_rate = 0.5 / (total_hits + total_misses)
        half_false_alarm_rate = 0.5 / (total_false_alarms + total_correct_rejections)

        hit_rate = total_hits / (total_hits + total_misses)
        if hit_rate == 1:
            hit_rate = 1 - half_hit_rate
        if hit_rate == 0:
            hit_rate = half_hit_rate

        false_alarm_rate = total_false_alarms / (total_false_alarms + total_correct_rejections)
        if false_alarm_rate == 1:
            false_alarm_rate = 1 - half_false_alarm_rate
        if false_alarm_rate == 0:
            false_alarm_rate = half_false_alarm_rate

        return norm.ppf(hit_rate) - norm.ppf(false_alarm_rate)

    @staticmethod
    def compute_accuracy(total_hits, total_false_alarms, total_misses, total_correct_rej):
        """
        :param total_hits : true positives
        :param total_false_alarms : false positives
        :param total_misses : false negatives
        :param total_correct_rej : true negatives
        """

        if total_hits == 0:
            return 0

        return (total_hits + total_correct_rej) / (total_hits + total_false_alarms + total_misses + total_correct_rej)

    @staticmethod
    def compute_pixel_distance(image_path1, image_path2):
        def _get_image_from_image_path(img_path):
            return Image.open(img_path)

        def _convert_to_np_array(img):
            return np.array(img.getdata()).astype(float)

        def _resize_image(img, img_width, img_height):
            return img.resize((img_width, img_height))

        img1 = _get_image_from_image_path(image_path1)
        img2 = _get_image_from_image_path(image_path2)
        if img1.size != img2.size:
            img2 = _resize_image(img2, img1.size[0], img1.size[1])

        img1_np = _convert_to_np_array(img1)
        img2_np = _convert_to_np_array(img2)

        return np.sqrt(((img1_np - img2_np) ** 2).mean())

    @staticmethod
    def compute_oneway_anova(mat1):
        f_stat, p_value = f_oneway(*mat1)
        return p_value <= 0.05, p_value

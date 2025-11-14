import numpy as np

from utils.msg_utils import Msg
from scipy import stats

class AnalysisUtils:
    @staticmethod
    def run_split_bootstrap_correlations(input_list, split_lower_num, num_iters, with_replacement=False):
        split_index = 1
        if split_lower_num > 1:
            split_index = len(input_list) // split_lower_num

        if split_index > len(input_list) - 1:
            Msg.print_error("ERROR [run_cross_validation]: split_lower_num is too large.")
            assert False

        split_correlations_list = []
        for _ in range(num_iters):
            np.random.shuffle(input_list)

            first_half = input_list[:split_index]
            second_half = input_list[split_index:]
            if with_replacement:
                first_half = np.random.choice(input_list[:split_index], split_index, replace=True)
                second_half = np.random.choice(input_list[split_index:], len(input_list) - split_index, replace=True)

            split_correlations_list.append(np.corrcoef(first_half, second_half)[0, 1])

        return split_correlations_list


    @staticmethod
    def t_test(x_list, y_list):
        t_stat, p_value = stats.ttest_ind(x_list, y_list, equal_var=False)
        return t_stat, p_value


    @staticmethod
    def correlation(x_list, y_list):
        cor, p_value = stats.pearsonr(x_list, y_list)
        return cor, p_value
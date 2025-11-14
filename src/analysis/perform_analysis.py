import click
import numpy as np

from src.analysis.parse_data import Parser
from src.data.wustl_data import WUSTLData, WUSTLBrainRegion, WUSTLFRType
from utils.compute_utils import ComputeUtils
from utils.file_utils import FileUtils
from utils.msg_utils import Msg
from utils.path_utils import PathUtils
from utils.plot_utils import PlotUtils
from utils.torch_utils import BackboneModelType
from utils.config_utils import AUXModelType, DOPTrainDatasetType
from src.modules.dop_module import DOPModelOutput


class AnalysisType:
    PERMUTATION_TEST = "permutation_test"

    COARSE_SPLIT_HALF = "coarse_split_half"
    FINE_SPLIT_HALF = "fine_split_half"

    LASSO_REGRESSION = "lasso_regression"

    ANALYZE_REGRESSION = "analyze_regression"


class AnalysisRegMetrics:
    CORR_R2 = "CORR_R2"
    BETA = "BETA"
    Y_PRED = "Y_PRED"


def perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br2_list=None, start_idx=None, end_idx=None):
    if wustl_fr_type == WUSTLFRType.PSTH_DATA and (start_idx is None or end_idx is None):
        Msg.print_error("Start and end index must be provided for PSTH data")
        assert False

    br1_neuron_id_list = []
    br2_neuron_id_list = []

    neuron_num1 = np.inf
    for region in br1_list:
        br1_neuron_id_list.append(human_data.get_neuron_ids_in_brain_region(region))
        if neuron_num1 > len(br1_neuron_id_list[-1]):
            neuron_num1 = len(br1_neuron_id_list[-1])

    neuron_num2 = np.inf
    if br2_list:
        for region in br2_list:
            br2_neuron_id_list.append(human_data.get_neuron_ids_in_brain_region(region))
            if neuron_num2 > len(br2_neuron_id_list[-1]):
                neuron_num2 = len(br2_neuron_id_list[-1])

    corr_list = []
    for _ in range(1000):
        neuron_ids1 = []
        for br_list in br1_neuron_id_list:
            neuron_ids1.extend(ComputeUtils.sample_without_replacement(br_list, neuron_num1 // 2))

        if br2_list:
            neuron_ids2 = []
            for br_list in br2_neuron_id_list:
                neuron_ids2.extend(ComputeUtils.sample_without_replacement(br_list, neuron_num2 // 2))
        else:
            neuron_ids2 = [n_id for br_list in br1_neuron_id_list for n_id in br_list if n_id not in neuron_ids1]

        fr_data_by_img1 = []
        for neuron_id in neuron_ids1:
            fr_data_by_img1.append(human_data.get_frs_list_by_neuron_id(neuron_id, wustl_fr_type))

        fr_data_by_img2 = []
        for neuron_id in neuron_ids2:
            fr_data_by_img2.append(human_data.get_frs_list_by_neuron_id(neuron_id, wustl_fr_type))

        if wustl_fr_type == WUSTLFRType.PSTH_DATA:
            fr_data_by_img1 = [sum(data[start_idx:end_idx]) for data in fr_data_by_img1]
            fr_data_by_img2 = [sum(data[start_idx:end_idx]) for data in fr_data_by_img2]

        bootstrapped_mean1 = ComputeUtils.compute_mean(fr_data_by_img1, 0)
        bootstrapped_mean2 = ComputeUtils.compute_mean(fr_data_by_img2, 0)
        corr_value, _ = ComputeUtils.compute_pearson_cor(bootstrapped_mean1, bootstrapped_mean2)
        corr_list.append(corr_value)

    return ComputeUtils.compute_mean(corr_list), ComputeUtils.compute_percentiles(corr_list)


def perform_one_with_all_correlation(human_data, wustl_fr_type, br1_list, br2_list=None, start_idx=None, end_idx=None):
    if wustl_fr_type == WUSTLFRType.PSTH_DATA and (start_idx is None or end_idx is None):
        Msg.print_error("Start and end index must be provided for PSTH data")
        assert False

    br1_neuron_ids = [n_id for region in br1_list for n_id in human_data.get_neuron_ids_in_brain_region(region)]
    if br2_list:
        br2_neuron_ids = [n_id for region in br2_list for n_id in human_data.get_neuron_ids_in_brain_region(region)]
    else:
        br2_neuron_ids = [n_id for region in br1_list for n_id in human_data.get_neuron_ids_in_brain_region(region)]

    fr_data_by_img1 = []
    for neuron_id in br1_neuron_ids:
        fr_data_by_img1.append(human_data.get_frs_list_by_neuron_id(neuron_id, wustl_fr_type))

    fr_data_by_img2 = []
    for neuron_id in br2_neuron_ids:
        fr_data_by_img2.append(human_data.get_frs_list_by_neuron_id(neuron_id, wustl_fr_type))

    if wustl_fr_type == WUSTLFRType.PSTH_DATA:
        fr_data_by_img1 = [sum(data[start_idx:end_idx]) for data in fr_data_by_img1]
        fr_data_by_img2 = [sum(data[start_idx:end_idx]) for data in fr_data_by_img2]

    br2_mean = ComputeUtils.compute_mean(fr_data_by_img2, 0)

    corr_list = []
    for fr_data in fr_data_by_img1:
        corr, _ = ComputeUtils.compute_pearson_cor(fr_data, br2_mean)
        corr_list.append(corr)

    return ComputeUtils.compute_mean(corr_list), ComputeUtils.compute_percentiles(corr_list)


def get_human_model_correlations(human_data, wustl_fr_type, br_list, model_data, start_end_idx=None, do_cat=False):
    if wustl_fr_type == WUSTLFRType.PSTH_DATA and start_end_idx is None:
        Msg.print_error("Start and end index must be provided for PSTH data")
        assert False

    br_neuron_id_list = []
    for region in br_list:
        br_neuron_id_list.extend(human_data.get_neuron_ids_in_brain_region(region))

    # neuron_num = np.inf
    # for region in br_list:
    #     br_neuron_id_list.append(human_data.get_neuron_ids_in_brain_region(region))
    #     if neuron_num > len(br_neuron_id_list[-1]):
    #         neuron_num = len(br_neuron_id_list[-1])

    corr_list = []
    for _ in range(1):
        neuron_ids = ComputeUtils.sample_without_replacement(br_neuron_id_list, len(br_neuron_id_list))

        # neuron_ids = []
        # for br_list in br_neuron_id_list:
        #     neuron_ids.extend(ComputeUtils.sample_without_replacement(br_list, neuron_num // 2))

        fr_data_by_img = []
        for neuron_id in neuron_ids:
            fr_data = human_data.get_frs_list_by_neuron_id(neuron_id, wustl_fr_type)
            fr_data_by_img.append(fr_data)

        if wustl_fr_type == WUSTLFRType.PSTH_DATA:
            fr_data_by_img = [sum(data[start_end_idx[0]:start_end_idx[1]]) for data in fr_data_by_img]

        human_fr_data = ComputeUtils.compute_mean(fr_data_by_img, 0)

        if do_cat:
            model_data = np.array(model_data)
            chunks_idx = np.split(np.arange(0, len(model_data)), 50)
            for _ in range(1000):
                sampled_idx = []
                for chunk in chunks_idx:
                    sampled_idx.append(ComputeUtils.sample_with_replacement(chunk, len(chunk)))

                human_mean_list = [sum(human_fr_data[i]) / len(i) for i in sampled_idx]
                model_mean_list = [sum(model_data[i]) / len(i) for i in sampled_idx]
                corr_value, _ = ComputeUtils.compute_pearson_cor(human_mean_list, model_mean_list)
                corr_list.append(corr_value)
        else:
            model_data = np.array(model_data)
            for _ in range(1000):
                sampled_idx = ComputeUtils.sample_with_replacement(np.arange(0, len(model_data)), len(model_data))

                corr_value, _ = ComputeUtils.compute_pearson_cor(human_fr_data[sampled_idx], model_data[sampled_idx])
                corr_list.append(corr_value)

    lower, upper = ComputeUtils.compute_percentiles(corr_list)
    return [ComputeUtils.compute_mean(corr_list), lower, upper]


def coarse_split_half_analysis(human_data, wustl_fr_type, model_data, out_path=None):
    br1_list = [WUSTLBrainRegion.LA, WUSTLBrainRegion.RA]
    br2_list = [WUSTLBrainRegion.LAH, WUSTLBrainRegion.RAH]
    br3_list = [WUSTLBrainRegion.LPH, WUSTLBrainRegion.RPH]

    corr0, err_bar0 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list)
    corr1, err_bar1 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br2_list)
    corr2, err_bar2 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br3_list)

    corr3, err_bar3 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list)
    corr4, err_bar4 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list, br3_list)

    corr5, err_bar5 = perform_split_half_correlation(human_data, wustl_fr_type, br3_list)

    model_name = AUXModelType.SP_AE
    model_metric = DOPModelOutput.BATCH_MSE_RECON_ERROR
    model_data_list = model_data[model_name][model_metric]
    corr6, err_bar6 = get_human_model_correlations(human_data, wustl_fr_type, br1_list, model_data_list)
    corr7, err_bar7 = get_human_model_correlations(human_data, wustl_fr_type, br2_list, model_data_list)
    corr8, err_bar8 = get_human_model_correlations(human_data, wustl_fr_type, br3_list, model_data_list)

    model_name = AUXModelType.AE + "_400"
    model_metric = DOPModelOutput.BATCH_MSE_RECON_ERROR
    model_data_list = model_data[model_name][model_metric]
    corr9, err_bar9 = get_human_model_correlations(human_data, wustl_fr_type, br1_list, model_data_list)
    corr10, err_bar10 = get_human_model_correlations(human_data, wustl_fr_type, br2_list, model_data_list)
    corr11, err_bar11 = get_human_model_correlations(human_data, wustl_fr_type, br3_list, model_data_list)

    model_name = AUXModelType.AE
    model_metric = DOPModelOutput.BATCH_MSE_RECON_ERROR
    model_data_list = model_data[model_name][model_metric]
    corr12, err_bar12 = get_human_model_correlations(human_data, wustl_fr_type, br1_list, model_data_list)
    corr13, err_bar13 = get_human_model_correlations(human_data, wustl_fr_type, br2_list, model_data_list)
    corr14, err_bar14 = get_human_model_correlations(human_data, wustl_fr_type, br3_list, model_data_list)

    model_name = AUXModelType.SP_AE
    model_metric = DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE
    model_data_list = model_data[model_name][model_metric]
    corr15, err_bar15 = get_human_model_correlations(human_data, wustl_fr_type, br1_list, model_data_list)
    corr16, err_bar16 = get_human_model_correlations(human_data, wustl_fr_type, br2_list, model_data_list)
    corr17, err_bar17 = get_human_model_correlations(human_data, wustl_fr_type, br3_list, model_data_list)

    correlation_matrix = [[corr0, corr1, corr2], [corr1, corr3, corr4], [corr2, corr4, corr5],
                          [corr6, corr7, corr8], [corr9, corr10, corr11],
                          [corr12, corr13, corr14], [corr15, corr16, corr17]]
    x_labels_list = ["amygdala", "ant. hippo", "post. hippo"]
    y_labels_list = ["amygdala", "ant. hippo", "post. hippo", "sp_ae", "ae 400", "ae 250", "distinctiveness"]
    PlotUtils.draw_correlation_heatmap(correlation_matrix, x_labels_list, y_labels_list, out_path)

    corr_to_plot = [corr0, corr3, corr5,
                    corr6, corr9, corr12, corr15,
                    corr7, corr10, corr13, corr16]
    err_to_plot = [err_bar0, err_bar3, err_bar5,
                   err_bar6, err_bar9, err_bar12, err_bar15,
                   err_bar7, err_bar10, err_bar13, err_bar16]
    x_labels_list = ["amyg", "ant. hippo", "post. hippo",
                     "sp_ae", "ae 400", "ae 250", "dist.",
                     "sp_ae", "ae 400", "ae 250", "dist."]
    color_id_list = [3, 3, 3,
                     4, 4, 4, 4,
                     5, 5, 5, 5]
    out_path = out_path.split(".")[0] + "_bar.pdf"
    PlotUtils.draw_bar_plot(corr_to_plot, err_to_plot, x_labels_list, color_id_list, out_path)


def finer_split_half_analysis(human_data, wustl_fr_type, out_path=None):
    br1_list = [WUSTLBrainRegion.LA]
    br2_list = [WUSTLBrainRegion.RA]
    br3_list = [WUSTLBrainRegion.LAH]
    br4_list = [WUSTLBrainRegion.RAH]
    br5_list = [WUSTLBrainRegion.LPH]
    br6_list = [WUSTLBrainRegion.RPH]

    corr0 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list)
    corr1 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br2_list)
    corr2 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br3_list)
    corr3 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br4_list)
    corr4 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br5_list)
    corr5 = perform_split_half_correlation(human_data, wustl_fr_type, br1_list, br6_list)

    corr6 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list)
    corr7 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list, br3_list)
    corr8 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list, br4_list)
    corr9 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list, br5_list)
    corr10 = perform_split_half_correlation(human_data, wustl_fr_type, br2_list, br6_list)

    corr11 = perform_split_half_correlation(human_data, wustl_fr_type, br3_list)
    corr12 = perform_split_half_correlation(human_data, wustl_fr_type, br3_list, br4_list)
    corr13 = perform_split_half_correlation(human_data, wustl_fr_type, br3_list, br5_list)
    corr14 = perform_split_half_correlation(human_data, wustl_fr_type, br3_list, br6_list)

    corr15 = perform_split_half_correlation(human_data, wustl_fr_type, br4_list)
    corr16 = perform_split_half_correlation(human_data, wustl_fr_type, br4_list, br5_list)
    corr17 = perform_split_half_correlation(human_data, wustl_fr_type, br4_list, br6_list)

    corr18 = perform_split_half_correlation(human_data, wustl_fr_type, br5_list)
    corr19 = perform_split_half_correlation(human_data, wustl_fr_type, br5_list, br6_list)

    corr20 = perform_split_half_correlation(human_data, wustl_fr_type, br6_list)

    correlation_matrix = [[corr0, corr1, corr2, corr3, corr4, corr5],
                          [corr1, corr6, corr7, corr8, corr9, corr10],
                          [corr2, corr7, corr11, corr12, corr13, corr14],
                          [corr3, corr8, corr12, corr15, corr16, corr17],
                          [corr4, corr9, corr13, corr16, corr18, corr19],
                          [corr5, corr10, corr14, corr17, corr19, corr20]]
    x_labels_list = ["LA", "RA", "LAH", "RAH", "LPH", "RPH"]
    PlotUtils.draw_correlation_heatmap(correlation_matrix, x_labels_list, x_labels_list, out_path)


def save_br_corr_results(h_data, fr_type, model_data_dict, model_metric_list, out_path=None, do_cat=False):
    corr_out_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_img_br_corr.csv")
    if do_cat:
        corr_out_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_cat_br_corr.csv")

    FileUtils.create_file(corr_out_filepath)

    img_names_list = h_data.get_img_names_list()

    br1_list = [WUSTLBrainRegion.LA, WUSTLBrainRegion.RA]
    br2_list = [WUSTLBrainRegion.LAH, WUSTLBrainRegion.RAH]
    br3_list = [WUSTLBrainRegion.LPH, WUSTLBrainRegion.RPH]

    for m_name, layer_dict in model_data_dict.items():
        for l_num, epoch_dict in layer_dict.items():
            for e_num, run_dict in epoch_dict.items():
                for r_num, img_dict in run_dict.items():
                    for m_metric in model_metric_list:
                        m_val = []
                        for img in img_names_list:
                            m_val.append(img_dict[img.lower()][m_metric])
                        c_list1 = get_human_model_correlations(h_data, fr_type, br1_list, m_val, None, do_cat)
                        c_list2 = get_human_model_correlations(h_data, fr_type, br2_list, m_val, None, do_cat)
                        c_list3 = get_human_model_correlations(h_data, fr_type, br3_list, m_val, None, do_cat)

                        out_row1 = [m_name.split("_")[-1], l_num, e_num, r_num, m_metric, "AMYG"] + c_list1
                        out_row2 = [m_name.split("_")[-1], l_num, e_num, r_num, m_metric, "A_HIPPO"] + c_list2
                        out_row3 = [m_name.split("_")[-1], l_num, e_num, r_num, m_metric, "P_HIPPO"] + c_list3

                        FileUtils.write_row_to_file(corr_out_filepath, out_row1)
                        FileUtils.write_row_to_file(corr_out_filepath, out_row2)
                        FileUtils.write_row_to_file(corr_out_filepath, out_row3)

                    print(f"Done: {m_name} {l_num} {e_num} {r_num}")


def save_metric_corr_results(human_data, model_data_dict, model_metric_list, out_path=None):
    corr_out_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_metric_corr.csv")
    FileUtils.create_file(corr_out_filepath)

    img_names_list = human_data.get_img_names_list()

    for m_name, layer_dict in model_data_dict.items():
        for l_num, epoch_dict in layer_dict.items():
            for e_num, run_dict in epoch_dict.items():
                for r_num, img_dict in run_dict.items():
                    m_values = {}
                    for m_metric in model_metric_list:
                        m_values[m_metric] = []
                        for img in img_names_list:
                            m_values[m_metric].append(img_dict[img.lower()][m_metric])
                    for m_metric1 in model_metric_list:
                        for m_metric2 in model_metric_list:
                            corr_val, _ = ComputeUtils.compute_pearson_cor(m_values[m_metric1], m_values[m_metric2])
                            out_list = [m_name.split("_")[-1], l_num, e_num, r_num, m_metric1, m_metric2, corr_val]
                            FileUtils.write_row_to_file(corr_out_filepath, out_list)


def save_svm_loss_scores(human_data, model_data_dict, model_metric_list, out_path=None):
    out_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_svm_loss.csv")
    FileUtils.create_file(out_filepath)

    img_names_list = human_data.get_img_names_list()

    for m_name, layer_dict in model_data_dict.items():
        for l_num, epoch_dict in layer_dict.items():
            for e_num, run_dict in epoch_dict.items():
                for r_num, img_dict in run_dict.items():
                    svm = img_dict[list(img_dict.keys())[0]][DOPModelOutput.SVM_SCORE]
                    for m_metric in model_metric_list:
                        m_val = []
                        for img in img_names_list:
                            m_val.append(img_dict[img.lower()][m_metric])

                        out_row = [m_name.split("_")[-1], l_num, e_num, r_num, m_metric, svm, np.mean(m_val)]
                        FileUtils.write_row_to_file(out_filepath, out_row)


def partial_correlation_analysis(human_data, wustl_fr_type, model_data_dict, model_metric_list, out_path):
    corr_out_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_partial_corr.csv")
    FileUtils.create_file(corr_out_filepath)

    img_names_list = human_data.get_img_names_list()

    br_labels = ["AMYG", "A_HIPPO", "P_HIPPO"]
    br1_list = [WUSTLBrainRegion.LA, WUSTLBrainRegion.RA]
    br2_list = [WUSTLBrainRegion.LAH, WUSTLBrainRegion.RAH]
    br3_list = [WUSTLBrainRegion.LPH, WUSTLBrainRegion.RPH]

    br_neuron_id_list = []
    for region in [br1_list, br2_list, br3_list]:
        br_neuron_id_list.append(human_data.get_neuron_ids_in_brain_region(region))

    human_fr_means = []
    for neuron_ids in br_neuron_id_list:
        fr_means_by_img = []
        for neuron_id in neuron_ids:
            fr_data = human_data.get_frs_list_by_neuron_id(neuron_id, wustl_fr_type)
            fr_means_by_img.append(fr_data)
        human_fr_means.append(ComputeUtils.compute_mean(fr_means_by_img, 0))

    for m_name, layer_dict in model_data_dict.items():
        for l_num, epoch_dict in layer_dict.items():
            for e_num, run_dict in epoch_dict.items():
                for r_num, img_dict in run_dict.items():
                    model_values = {}
                    for m_metric in model_metric_list:
                        model_values[m_metric] = []
                        for img in img_names_list:
                            value = img_dict[img.lower()][m_metric]
                            if not isinstance(value, float):
                                value = value.item()
                            model_values[m_metric].append(value)

                    for h_label, human_frs in zip(br_labels, human_fr_means):
                        for i, m_metric1 in enumerate(model_metric_list[:-1]):
                            for m_metric2 in model_metric_list[i + 1:]:
                                c12_list = []
                                c21_list = []
                                for _ in range(1000):
                                    m1_list = np.array(model_values[m_metric1])
                                    m2_list = np.array(model_values[m_metric2])
                                    idx = ComputeUtils.sample_with_replacement(np.arange(0, len(m1_list)), len(m1_list))
                                    corr12, corr21 = ComputeUtils.compute_partial_cor(m1_list[idx].tolist(),
                                                                                      m2_list[idx].tolist(),
                                                                                      human_frs[idx].tolist())
                                    c12_list.append(corr12[1])
                                    c21_list.append(corr21[1])
                                m12 = ComputeUtils.compute_mean(c12_list)
                                l12, u12 = ComputeUtils.compute_percentiles(c12_list)

                                m21 = ComputeUtils.compute_mean(c21_list)
                                l21, u21 = ComputeUtils.compute_percentiles(c21_list)

                                out_list = [m_name.split("_")[-1], l_num, e_num, r_num, h_label,
                                            m_metric1, m_metric2, m12, l12, u12, m21, l21, u21]
                                FileUtils.write_row_to_file(corr_out_filepath, out_list)


def save_img_wise_results(h_data, fr_type, model_data_dict, model_metric_list, out_path=None):
    brain_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_human_values.csv")
    model_filepath = PathUtils.join(out_path, list(model_data_dict.keys())[0] + "_model_values.csv")

    FileUtils.create_file(brain_filepath)
    FileUtils.create_file(model_filepath)

    img_names_list = h_data.get_img_names_list()

    return_data_list = [img_names_list]

    br1_list = [WUSTLBrainRegion.LA, WUSTLBrainRegion.RA]
    br2_list = [WUSTLBrainRegion.LAH, WUSTLBrainRegion.RAH]
    br3_list = [WUSTLBrainRegion.LPH, WUSTLBrainRegion.RPH]

    for br_list in [br1_list, br2_list, br3_list]:
        br_neuron_id_list = []
        for region in br_list:
            br_neuron_id_list.extend(h_data.get_neuron_ids_in_brain_region(region))

        fr_data_by_img = []
        for neuron_id in br_neuron_id_list:
            fr_data = h_data.get_frs_list_by_neuron_id(neuron_id, fr_type)
            fr_data_by_img.append(fr_data)

        return_data_list.append(ComputeUtils.compute_mean(fr_data_by_img, 0))

    FileUtils.write_row_to_file(brain_filepath, ["img", "amyg", "a_hippo", "p_hippo"])
    for row_data in list(zip(*return_data_list)):
        FileUtils.write_row_to_file(brain_filepath, row_data)

    FileUtils.write_row_to_file(model_filepath, ["model", "layer", "epoch", "metric", "img"])
    for m_name, layer_dict in model_data_dict.items():
        for l_num, epoch_dict in layer_dict.items():
            for e_num, run_dict in epoch_dict.items():
                for m_metric in model_metric_list:
                    for img in img_names_list:
                        run_avg_values = []
                        for r_num, img_dict in run_dict.items():
                            run_avg_values.append(img_dict[img.lower()][m_metric])
                        out_val = ComputeUtils.compute_mean(run_avg_values)
                        FileUtils.write_row_to_file(model_filepath, [m_name, l_num, e_num, m_metric, img, out_val])


@click.command()
@click.option('-aux', "aux_model", default="autoencoder_800", type=click.STRING, help='destination path to copy')
def main(aux_model):
    dataset_name = DOPTrainDatasetType.IMAGENET
    human_data = WUSTLData(dataset_name)
    wustl_fr_type = WUSTLFRType.COUNT_ALL

    backbone_name = BackboneModelType.VGG

    model_metric_list = [DOPModelOutput.BATCH_MSE_RECON_ERROR,
                         DOPModelOutput.BATCH_DISTINCTIVENESS_SCORE,
                         DOPModelOutput.DISTINCTIVENESS_TOP1,
                         DOPModelOutput.DISTINCTIVENESS_TOP5,
                         DOPModelOutput.SVM_SCORE]

    out_path = PathUtils.get_out_eval_imagenet()

    # -------------------------------------------
    model_data_dict = Parser.get_model_data(aux_model, dataset_name, backbone_name, model_metric_list)

    save_br_corr_results(human_data, wustl_fr_type, model_data_dict, model_metric_list[:-1], out_path, False)
    save_br_corr_results(human_data, wustl_fr_type, model_data_dict, model_metric_list[:-1], out_path, True)
    save_metric_corr_results(human_data, model_data_dict, model_metric_list[:-1], out_path)
    save_svm_loss_scores(human_data, model_data_dict, model_metric_list[:-1], out_path)
    partial_correlation_analysis(human_data, wustl_fr_type, model_data_dict, model_metric_list[:-1], out_path)
    save_img_wise_results(human_data, wustl_fr_type, model_data_dict, model_metric_list[:-1], out_path)


if __name__ == "__main__":
    main()

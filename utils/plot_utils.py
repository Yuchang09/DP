import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy import stats

COLOR_LIST = ["#069285", "#701b1b", "#06454e", "#b15c47", "#79b5e0", "#6ed5c0"]


class PlotUtils:
    @staticmethod
    def draw_scatter_plot(x_list, y_list, title, x_label, y_label, x_lim=0.04, y_lim=0.04, annotations=None):
        x_list = np.array(x_list)
        y_list = np.array(y_list)

        if len(x_list) == 0 or len(y_list) == 0:
            return

        sns.set(style='whitegrid')
        sns.set_palette("pastel")
        sns.color_palette("RdPu", 20)
        plt.grid(b=None)
        plt.gca().set_aspect('equal')

        plt.xlim(min(x_list) - x_lim, max(x_list) + x_lim)
        plt.ylim(min(y_list) - y_lim, max(y_list) + y_lim)

        slope, intercept, r, p, _ = stats.linregress(x=x_list, y=y_list)

        scatter_kws = {"color": "#12314e", "linewidth": 0, "s": 200, "zorder": 10}

        sns.regplot(x=x_list, y=y_list, line_kws={"color": "#a8a4a4"}, scatter_kws=scatter_kws, fit_reg=True)
        plt.title(title)
        plt.xlabel(x_label)
        plt.ylabel(y_label)

        for i in range(len(x_list)):
            if annotations:
                plt.annotate(annotations[i], (x_list[i], y_list[i]))

        plt.text(min(x_list), np.ceil(max(y_list)), 'r=' + str(np.mean(r)) + "; p=" + str(p), ha='left', va='top')
        plt.show()

    @staticmethod
    def draw_bar_plot(y_values_list, y_values_err, x_labels, color_id_list=None, save_path=None):
        plt.figure()

        color_list = COLOR_LIST[:len(y_values_list)]
        if color_id_list:
            color_list = [COLOR_LIST[color_id] for color_id in color_id_list]

        x_positions = np.arange(len(y_values_list))
        ax = sns.barplot(x=x_positions, y=y_values_list, capsize=0.2, palette=color_list)

        if y_values_err:
            lower_errors = [y_value - err[0] for y_value, err in zip(y_values_list, y_values_err)]
            upper_errors = [err[1] - y_value for y_value, err in zip(y_values_list, y_values_err)]
            plt.errorbar(x_positions, y_values_list, yerr=[lower_errors, upper_errors],
                         fmt='none', ecolor='black', capsize=5, elinewidth=1.5)

        plt.xticks(x_positions, x_labels, rotation=45, ha="right")
        ax.yaxis.grid(False)
        ax.xaxis.grid(False)
        ax.set_axisbelow(True)
        ax.set_xticklabels(ax.get_xticklabels(), fontsize=8, rotation=90)
        plt.ylabel("Correlations", fontsize=10)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
            plt.close()

    def draw_mulitple_bar_plot(categories, y_values_list, y_values_err, x_labels, color_id_list=None, save_path=None):
        x = np.arange(len(categories))
        width = 0.2

        fig, ax = plt.subplots()

        color_list = COLOR_LIST[:len(y_values_list)]
        if color_id_list:
            color_list = [COLOR_LIST[color_id] for color_id in color_id_list]


        for i, (value, limit, color) in enumerate(zip(y_values_list, y_values_err, color_list)):
            lower_error = [v - l[0] for v, l in zip(value, limit)]  # value - lower limit
            upper_error = [l[1] - v for v, l in zip(value, limit)]  # upper limit - value
                
            ax.bar(x + (i - 1) * width, value, width, 
                yerr=[lower_error, upper_error], capsize=5, label=x_labels[i], color=color)
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.set_xlabel("Categories")
        ax.set_ylabel("Correlations")
        ax.legend()

        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
            plt.close()

    @staticmethod
    def draw_line_plot(x_values_list, y_values_list_list, y_labels_list, save_path=None):
        plt.figure()

        if not isinstance(y_values_list_list[0], list):
            y_values_list_list = [y_values_list_list]
        if not isinstance(y_labels_list, list):
            y_labels_list = [y_labels_list]
        for index, label in enumerate(y_labels_list):
            mean_values = y_values_list_list[index]
            sns.lineplot(x=x_values_list, y=mean_values, label=label, marker="o")

        plt.axhline(y=0, color='gray', linestyle='--', linewidth=1)

        plt.gca().yaxis.set_major_locator(MultipleLocator(0.05))
        plt.legend()
        plt.grid(False)

        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
            plt.close()

    @staticmethod
    def draw_correlation_heatmap(correlation_mat, x_labels, y_labels, save_path=None):
        correlation_mat = np.array(correlation_mat)
        plt.figure()

        ax = sns.heatmap(correlation_mat, annot=correlation_mat, cmap="Blues", fmt=".2f", square=True,
                         xticklabels=x_labels, yticklabels=y_labels)

        ax.set_xticklabels(ax.get_xticklabels(), fontsize=5, rotation=0)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=5)

        plt.title("Correlation Heatmap")

        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()
            plt.close()

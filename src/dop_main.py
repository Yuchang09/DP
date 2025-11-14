import click
import torch

from src.modules.generic_module import DatasetComparator
from src.train.imagenet_trainer import ImagenetTrainer, ImagenetDistinctivenessTrainer
from src.train.dop_trainer import DOPTrainer
from utils.config_utils import DOPTrainConfig, DOPEvalConfig
from utils.file_utils import FileUtils
from utils.path_utils import PathUtils

torch.set_float32_matmul_precision('medium')
torch.cuda.empty_cache()


@click.command()
@click.option('-r', "run_num", default=1, type=click.INT, help='specifies the run number of training')
@click.option('-ln', "layer_num", default=1, type=click.INT, help='specifies the layer number of the backbone model')
@click.option('-en', "epoch_num", default=100, type=click.INT, help='specifies the epoch number for evaluation')
@click.option('-t', "mode_train", default=False, is_flag=True, help='true if training')
@click.option('-ei', "mode_eval_imagenet", default=False, is_flag=True, help='true if evaluating Imagenet')
@click.option('-ec', "mode_eval_coco", default=False, is_flag=True, help='true if evaluating COCO')
@click.option('-svm', "mode_eval_svm", default=False, is_flag=True, help='true if evaluating SVMs')
@click.option('-ii', "mode_imagenet", default=False, is_flag=True, help='true if saving imagenet activations')
@click.option('-cc', "mode_copy", default=False, is_flag=True, help='true if copying files')
@click.option('-cm', "mode_compare", default=False, is_flag=True, help='true if comparing files')
@click.option('-ld', "mode_l2_dist", default=False, is_flag=True, help='true if comparing files')
@click.option('-src', "src_path", default="", type=click.STRING, help='source path to copy')
@click.option('-dst', "dst_path", default="", type=click.STRING, help='destination path to copy')
def main(run_num, layer_num, epoch_num,
         mode_train, mode_eval_imagenet, mode_eval_coco, mode_eval_svm, mode_imagenet,
         mode_copy, mode_compare, mode_l2_dist, src_path, dst_path):

    if mode_train:
        dop_imagenet_trainer = DOPTrainer(layer_num, run_sampler=False, num_workers=DOPTrainConfig.NUM_WORKERS)
        dop_imagenet_trainer.train(run_num)

    if mode_eval_imagenet:
        dop_imagenet_trainer = DOPTrainer(layer_num, run_sampler=False, num_workers=DOPEvalConfig.NUM_WORKERS)
        dop_imagenet_trainer.eval_imagenet(run_num, epoch_num)
    elif mode_eval_coco:
        dop_imagenet_trainer = DOPTrainer(layer_num, run_sampler=False, num_workers=DOPEvalConfig.NUM_WORKERS)
        dop_imagenet_trainer.eval_coco(run_num, epoch_num)
    elif mode_eval_svm:
        dop_imagenet_trainer = DOPTrainer(layer_num, run_sampler=False, num_workers=DOPEvalConfig.NUM_WORKERS)
        dop_imagenet_trainer.eval_imagenet_svm(run_num, epoch_num)

    if mode_imagenet:
        imagenet_trainer = ImagenetTrainer(rand_sample_size=DOPTrainConfig.DOP_INPUTS_LEN)
        imagenet_trainer.train(run_num)

    if mode_copy:
        FileUtils.copy_dir(src_path, dst_path)

    if mode_compare:
        if src_path == "":
            src_path = DOPTrainConfig.EVAL_IMAGENET_DATASET_DIRPATH

        if dst_path == "":
            dst_path = DOPTrainConfig.TRAIN_DIRPATH

        identical_images_list = DatasetComparator.compare(src_path, dst_path)

        out_filepath = PathUtils.join(PathUtils.get_out_dir_path(), "identical_images.csv")
        FileUtils.create_file(out_filepath)

        for row in identical_images_list:
            FileUtils.write_row_to_file(out_filepath, row)

    if mode_l2_dist:
        imagenet_distinctiveness = ImagenetDistinctivenessTrainer()
        imagenet_distinctiveness.train(run_num)


if __name__ == "__main__":
    main()
    # dop_imagenet_trainer = DOPTrainer(7, run_sampler=False, num_workers=DOPEvalConfig.NUM_WORKERS)
    # dop_imagenet_trainer.eval_imagenet_svm(1, 1)
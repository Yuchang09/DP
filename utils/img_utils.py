import hashlib
import numpy as np

from PIL import Image


class ImgUtils:
    @staticmethod
    def get_img_as_np_array(image_filepath):
        return np.array(Image.open(image_filepath))

    @staticmethod
    def get_pil_img_from_array(img_as_array):
        return Image.fromarray(img_as_array)

    @staticmethod
    def get_pil_img(image_filepath):
        return ImgUtils.get_pil_img_from_array(ImgUtils.get_img_as_np_array(image_filepath))

    @staticmethod
    def get_img_similarity_score(np_img_1, np_img_2):
        if np_img_1.shape != np_img_2.shape:
            np_img_1 = np.resize(np_img_1, np_img_2.shape)

        d = (np_img_1 - np_img_2).astype(float)
        return np.mean(np.sqrt(np.einsum('...i,...i->...', d, d)))

    @staticmethod
    def get_img_hash(image_path):
        with open(image_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()

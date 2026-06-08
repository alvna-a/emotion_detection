import numpy as np
import imageio
import cv2


def preprocess_input(x, v2=True):
    x = x.astype('float32')
    x = x / 255.0
    if v2:
        x = x - 0.5
        x = x * 2.0
    return x


def _imread(image_name):
    return np.array(imageio.v2.imread(image_name))


def _imresize(image_array, size):
    # size di scipy adalah (height, width), cv2.resize pakai (width, height)
    if isinstance(size, (tuple, list)):
        return cv2.resize(image_array, (size[1], size[0]))
    else:
        # jika size adalah float (skala), hitung dimensi baru
        h, w = image_array.shape[:2]
        return cv2.resize(image_array, (int(w * size), int(h * size)))


def to_categorical(integer_classes, num_classes=2):
    integer_classes = np.asarray(integer_classes, dtype='int')
    num_samples = integer_classes.shape[0]
    categorical = np.zeros((num_samples, num_classes))
    categorical[np.arange(num_samples), integer_classes] = 1
    return categorical
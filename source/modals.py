import cv2
import numpy as np
from skimage.feature import local_binary_pattern, hog
from skimage import exposure


# LBP - fp
def preprocess_img(img):
    img = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
    # Contrast Limited Adaptive Histogram Equalization - lokalny kontrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def extract_fp_lbp(path, return_image=False, P=8, R=1):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    img = preprocess_img(img)

    lbp = local_binary_pattern(img, P=P, R=R, method="uniform")
    n_bins = P + 2
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins))
    hist = hist.astype("float32")
    hist /= hist.sum() + 1e-6

    if return_image:
        lbp_img = exposure.rescale_intensity(
            lbp, in_range='image', out_range=(0, 255)).astype(np.uint8)
        return hist, lbp_img

    return hist


# LBP - face
def extract_face_lbp(path, return_image=False, P=8, R=1, grid_x=7, grid_y=8):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = preprocess_img(img)
    h, w = img.shape

    step_x = w // grid_x
    step_y = h // grid_y
    features = []

    for i in range(grid_y):
        for j in range(grid_x):
            roi = img[i*step_y:(i+1)*step_y, j*step_x:(j+1)*step_x]
            lbp = local_binary_pattern(roi, P=P, R=R, method='uniform')
            n_bins = P + 2
            hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins))
            hist = hist.astype("float32")
            hist /= hist.sum() + 1e-6
            features.extend(hist)

    features = np.array(features, dtype="float32")
    features /= np.linalg.norm(features) + 1e-6

    if return_image:
        lbp_full = local_binary_pattern(img, P=P, R=R, method='uniform')
        lbp_img = exposure.rescale_intensity(lbp_full, in_range='image', out_range=(0,255)).astype(np.uint8)
        return features, lbp_img

    return features


def extract_face_hog(path, return_image=False):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    img = preprocess_img(img)

    features, hog_image = hog(
        img,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        feature_vector=True,
        visualize=True
    )
    features = features.astype("float32")
    features /= np.linalg.norm(features) + 1e-6

    if return_image:
        hog_img = exposure.rescale_intensity(
            hog_image, out_range=(0, 255)).astype(np.uint8)
        return features, hog_img
    return features

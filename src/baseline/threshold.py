import numpy as np
from skimage.filters import threshold_otsu

def built_mask(ndvi, ndbi):
    t = threshold_otsu(ndbi)              # ngưỡng tự động cho NDBI
    mask = (ndbi > t) & (ndvi < 0.2)      # loại thảm thực vật
    return mask.astype("uint8"), t
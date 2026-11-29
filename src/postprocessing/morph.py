import numpy as np
from skimage.morphology import (binary_opening, binary_closing, disk,
                                remove_small_objects, remove_small_holes)

def clean_mask(mask, min_obj=20, min_hole=20, radius=1):
    """Mở và đóng hình thái học, sau đó xóa vùng nhỏ và lỗ nhỏ."""
    m = mask.astype(bool)
    m = binary_opening(m, disk(radius))
    m = binary_closing(m, disk(radius))
    m = remove_small_objects(m, min_size=min_obj)
    m = remove_small_holes(m, area_threshold=min_hole)
    return m.astype(np.uint8)
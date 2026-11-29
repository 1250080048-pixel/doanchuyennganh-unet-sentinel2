import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

SRC = "data/scene.tif"
DST = "data/scene_utm.tif"
DST_CRS = "EPSG:32648"  # UTM zone 48N, phù hợp với TP.HCM

with rasterio.open(SRC) as src:
    transform, width, height = calculate_default_transform(
        src.crs, DST_CRS, src.width, src.height, *src.bounds, resolution=10)
    profile = src.profile.copy()
    profile.update(crs=DST_CRS, transform=transform,
                   width=width, height=height, driver="GTiff")
    with rasterio.open(DST, "w", **profile) as dst:
        for i in range(1, src.count + 1):
            reproject(source=rasterio.band(src, i),
                      destination=rasterio.band(dst, i),
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=transform, dst_crs=DST_CRS,
                      resampling=Resampling.bilinear)

print("Xong:", DST, width, height)
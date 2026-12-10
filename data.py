import xarray as xr
import earthaccess

auth = earthaccess.login()

#PRODUCT DETAILS FOR DATA COLLECTION#
###################################################
# Wind product: CCMP_WINDS_10M6HR_L4_V3.1         #
# Sea Surface Temperature Product: MODISA_L2_SST  #
# Chlorophyll product: PACE_OCI_L2_BGC            #
###################################################
results = earthaccess.search_data(
    short_name='MODISA_L2_SST',
    temporal=('2015-04-30','2025-04-30'),
    bounding_box=(-122.2, 36.5, -121.7, 37.1)
)

print(len(results))

files = earthaccess.download(results, local_path='./data/wind2')



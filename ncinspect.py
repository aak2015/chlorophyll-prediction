import netCDF4 as nc

ds = nc.Dataset("data/wind2/CCMP_Wind_Analysis_20250501_V03.1_L4.nc")

print("Top-level groups:", list(ds.groups.keys()))
print("Top-level variables:", list(ds.variables.keys()))

def walk(group, indent=0):
    for name, subgroup in group.groups.items():
        print(" " * indent + f"[group] {name}")
        print(" " * indent + f"  variables: {list(subgroup.variables.keys())}")
        walk(subgroup, indent + 4)

walk(ds)
ds.close()
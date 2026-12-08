# %% [markdown]
# # RPGFMCW LDR-mode E2E comparison 
# - after conversation with JM, check the LDR mode implementation
# - test case https://cloudnet.fmi.fi/instrument/19156417-0f8a-4686-ac5d-9d51f62229d7/raw-files?date=2026-04-06
# - https://cloudnet.fmi.fi/search/data?site=hyytiala&dateFrom=2026-04-06&dateTo=2026-04-06&product=categorize
# 
# - and th manual for reference: https://www.radiometer-physics.de/download/PDF/Cloud%20Radar/RPG-FMCW-Operation%20and%20SW_Manual.pdf
# 
# Aim is to compare lv0 (binary) processed peakTree with lv1 (binary/netcdf)

# %%
from pathlib import Path

import xarray as xr
import numpy as np

import sys
sys.path.append('../peakTree/')
import peakTree

from rpgpy import read_rpg

import matplotlib
import matplotlib.pyplot as plt

import cmcrameri.cm as cmc

# %%

# %%
file_lv0 = list(Path('data_test_cases').glob('260406*.LV0'))[0]

file_ref = file_lv0.with_suffix('.LV1')
file_lv0, file_ref

# %%

dt_input = peakTree.load_rpgbinary(file_lv0)

# %%

dt_rgspecgramm = dt_input.sel(time='2026-04-06T05:20:00', method="nearest")

r = 2600
#r = 900
#r = 4500
#r = 4000
node = next(
    n for n in dt_rgspecgramm.subtree
    if n.has_data
    and n["range_min"].item() <= r < n["range_max"].item()
)
singlespec = node.to_dataset().sel(range=r, method="nearest")


fig,ax = plt.subplots()

#ax.step(singlespec.doppler, 10*np.log10(singlespec['Z']-singlespec['noise']))
#ax.step(singlespec.doppler, 10*np.log10(singlespec['Zcx']-singlespec['noise_cx']))

ax.step(singlespec.doppler, 10*np.log10(singlespec['Z']))
ax.step(singlespec.doppler, 10*np.log10(singlespec['Zcx']))
#print(singlespec['Zcx'])

#ax.axhline(10*np.log10(singlespec['noise']), color='C0')
ax.axhline(10*np.log10(singlespec['noise']), color='C0', ls='--')
#ax.axhline(10*np.log10(singlespec['noise_cx']), color='C1')
ax.axhline(10*np.log10(singlespec['noise_cx']), color='C1', ls='--')

#ax.set_xlim(-4, 4)

# %%


# %%

def noise_thresholding(ds, config): 
    if not ds:
        return None
    ds = ds.copy()
    ds['noise_mask'] = ds['Z'] < ds['noise']*config['Q']
    return ds

dt_input = peakTree.map_over_dataset_nested_args(dt_input, noise_thresholding, {'Q': 0.3})

# %%
meta={
    'Z': ['M0', 'M1', 'M2', 'M3', 'P'],
    'Zcx': ['M0', 'P'],
    'Zco': ['M0'],
    }


dt_rect = peakTree.to_tree(
    dt_input,
    {'width_thres': 0.1, 'prom_thres': 1},
    meta
)

# %%

combined_ds = xr.concat([dt_rect[child].to_dataset() for child in dt_rect.keys()], dim='range')

# %%
#combined_ds['LDR'] = xr.where(
#    combined_ds['Zcx_M0'] < 10**(-49/10), -999, combined_ds['Zcx_M0'] / combined_ds['Z_M0'])
combined_ds['LDR'] = xr.where(
    combined_ds['Zcx_M0'] < 10**(-49/10), -999, combined_ds['Zcx_M0'] / combined_ds['Zco_M0'])

# %%
import datetime
header, data = read_rpg(file_ref)

print(data.keys())
print(header.keys())

# %%

offset = (datetime.datetime(2001,1,1) - datetime.datetime(1970, 1, 1)).total_seconds()
ts = offset*1e3 + data['Time']*1e3 + data['MSec']

# %%
from rpgpy import rpg2nc
file_ref_rpgpy = file_ref.with_suffix('.LV1.rpgpy.nc')
rpg2nc(file_ref, file_ref_rpgpy)


# %%
import datetime
with xr.open_dataset(file_ref_rpgpy) as ds_ref:

    ds_ref.load()


offset = (datetime.datetime(2001,1,1) - datetime.datetime(1970, 1, 1)).total_seconds()
ds_ref['time'] = (offset*1e3 + ds_ref['time']*1e3 + ds_ref['time_ms']).astype('datetime64[ms]')
#with xr.set_options(display_max_rows=200):
#    print(ds_ref)

#ds_ref = ds_ref.rename({
#    "Time": "time",
#})


ds_ref

# %%
ds_ref

# %%

fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True, sharey=True)

pcmesh1 = axes[0].pcolormesh(
    combined_ds['time'], combined_ds['range'], 10*np.log10(combined_ds['Z_M0'].isel(node=0)).T,
    shading='nearest',
    vmin=-45, vmax=10,
    cmap=cmc.roma_r
)
axes[0].set_title(f'Z node 0')
fig.colorbar(pcmesh1, ax=axes[0], label=f'Z')

pcmesh2 = axes[1].pcolormesh(
    ds_ref['time'], ds_ref['range_layers'], 10*np.log10(ds_ref['Ze']).T,
    shading='nearest',
    vmin=-45, vmax=10,
    cmap=cmc.roma_r
)
axes[1].set_title('Ze lv1')
fig.colorbar(pcmesh2, ax=axes[1], label='Ze lv1')

diff = 10*np.log10(ds_ref['Ze']) - 10*np.log10(combined_ds['Z_M0'].isel(node=0))
mean = diff.mean().values  # compute mean once before plotting
pcmesh3 = axes[2].pcolormesh(
    ds_ref['time'], ds_ref['range_layers'], diff.T,
    shading='nearest',
    vmin=-5, vmax=5,
    cmap=cmc.vik
)
axes[2].set_title('Difference: lv1 Z - peakTree Z (node 0)')
fig.colorbar(pcmesh3, ax=axes[2], label='Difference')

# Shared x-axis formatting
for ax in axes:
    ax.set_ylabel('Range [m]')
    ax.xaxis.set_major_locator(matplotlib.dates.MinuteLocator(interval=10))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%H:%M'))
    ax.set_ylim(0, 6000)

# Annotate mean on the bottom subplot
fig.text(0.99, 0.95, f"mean {mean:.3f}", 
         horizontalalignment='right', transform=axes[2].transAxes)

fig.suptitle(file_ref_rpgpy.name, fontsize=12, y=0.95)

fig.tight_layout(rect=[0, 0, 1, 0.97])  # adjust for suptitle if present

outname = f"{file_lv0.stem}_comparison_lv1_rpgpy_pT_Z.png"
fig.savefig(outname, dpi=200)

# %%

fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True, sharey=True)

# Top subplot: LDR from combined_ds (node 0)
pcmesh1 = axes[0].pcolormesh(
    combined_ds['time'], combined_ds['range'], 10*np.log10(combined_ds['LDR'].isel(node=0)).T,
    shading='nearest',
    vmin=-30, vmax=0,
    cmap=cmc.roma_r
)
axes[0].set_title(f'LDR node 0')
fig.colorbar(pcmesh1, ax=axes[0], label=f'LDR node {0}')

# Middle subplot: LDR from lv1.nc
pcmesh2 = axes[1].pcolormesh(
    ds_ref['time'], ds_ref['range_layers'], ds_ref['ldr'].T,
    shading='nearest',
    vmin=-30, vmax=0,
    cmap=cmc.roma_r
)
axes[1].set_title('LDR lv1')
fig.colorbar(pcmesh2, ax=axes[1], label='LDR')

# Bottom subplot: Difference (LDR - LDR)
diff = ds_ref['ldr'] - 10*np.log10(combined_ds['LDR'].isel(node=0))
mean = diff.mean().values  # compute mean once before plotting
pcmesh3 = axes[2].pcolormesh(
    ds_ref['time'], ds_ref['range_layers'], diff.T,
    shading='nearest',
    vmin=-5, vmax=5,
    cmap=cmc.vik
)
axes[2].set_title('Difference: lv1 LDR - peakTree LDR (node 0)')
fig.colorbar(pcmesh3, ax=axes[2], label='Difference')

# Shared x-axis formatting
for ax in axes:
    ax.set_ylabel('Range [m]')
    ax.xaxis.set_major_locator(matplotlib.dates.MinuteLocator(interval=10))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%H:%M'))
    ax.set_ylim(0, 6000)

# Annotate mean on the bottom subplot
fig.text(0.99, 0.95, f"mean {mean:.3f}", 
         horizontalalignment='right', transform=axes[2].transAxes)

fig.suptitle(file_ref_rpgpy.name, fontsize=12, y=0.95)

fig.tight_layout(rect=[0, 0, 1, 0.97])  # adjust for suptitle if present
outname = f"{file_lv0.stem}_comparison_lv1_rpgpy_pT_LDR.png"
fig.savefig(outname, dpi=200)

# %%
import datetime
file_ref_nc = file_ref.with_suffix('.LV1.NC')

with xr.open_dataset(file_ref_nc) as ds_ref:
    ds_ref.load()

offset = (datetime.datetime(2001,1,1) - datetime.datetime(1970, 1, 1)).total_seconds()
ds_ref['Time'] = (offset*1e3 + ds_ref['Time']*1e3 + ds_ref['Timems']).astype('datetime64[ms]')
#ds_ref['time'] = (ds_ref['time']*1e6 + ds_ref['microsec']).astype('datetime64[us]')
#with xr.set_options(display_max_rows=200):
#    print(ds_ref)

ds_ref = ds_ref.rename({
    "Time": "time",
})

ds_ref

# %%
ze = xr.concat(
    [
        ds_ref["C1ZE"].rename({"C1Range": "Range"}),
        ds_ref["C2ZE"].rename({"C2Range": "Range"}),
        ds_ref["C3ZE"].rename({"C3Range": "Range"}),
    ],
    dim="Range",
)

ze = ze.rename({
    "Range": "range",
})

ldr = xr.concat(
    [
        ds_ref["C1LDR"].rename({"C1Range": "Range"}),
        ds_ref["C2LDR"].rename({"C2Range": "Range"}),
        ds_ref["C3LDR"].rename({"C3Range": "Range"}),
    ],
    dim="Range",
)

ldr = ldr.rename({
    "Range": "range",
})
ldr = ldr.where(ldr >= -99)

# %%

fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True, sharey=True)

pcmesh1 = axes[0].pcolormesh(
    combined_ds['time'], combined_ds['range'], 10*np.log10(combined_ds['Z_M0'].isel(node=0)).T,
    shading='nearest',
    vmin=-45, vmax=10,
    cmap=cmc.roma_r
)
axes[0].set_title(f'Z node 0')
fig.colorbar(pcmesh1, ax=axes[0], label=f'Z')

pcmesh2 = axes[1].pcolormesh(
    ze['time'], ze['range'], 10*np.log10(ze).T,
    shading='nearest',
    vmin=-45, vmax=10,
    cmap=cmc.roma_r
)
axes[1].set_title('Ze lv1')
fig.colorbar(pcmesh2, ax=axes[1], label='Ze node 0')

diff = 10*np.log10(ze) - 10*np.log10(combined_ds['Z_M0'].isel(node=0))
mean = diff.mean().values  # compute mean once before plotting
pcmesh3 = axes[2].pcolormesh(
    ze['time'], ze['range'], diff.T,
    shading='nearest',
    vmin=-5, vmax=5,
    cmap=cmc.vik
)
axes[2].set_title('Difference: lv1 Z - peakTree Z (node 0)')
fig.colorbar(pcmesh3, ax=axes[2], label='Difference')

# Shared x-axis formatting
for ax in axes:
    ax.set_ylabel('Range [m]')
    ax.xaxis.set_major_locator(matplotlib.dates.MinuteLocator(interval=10))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%H:%M'))
    ax.set_ylim(0, 6000)

# Annotate mean on the bottom subplot
fig.text(0.99, 0.95, f"mean {mean:.3f}", 
         horizontalalignment='right', transform=axes[2].transAxes)

fig.suptitle(file_ref_nc.name, fontsize=12, y=0.95)

fig.tight_layout(rect=[0, 0, 1, 0.97])  # adjust for suptitle if present

outname = f"{file_lv0.stem}_comparison_lv1_pT_Z.png"
fig.savefig(outname, dpi=200)

# %%

fig, axes = plt.subplots(3, 1, figsize=(10, 12), sharex=True, sharey=True)

# Top subplot: LDR from combined_ds (node 0)
pcmesh1 = axes[0].pcolormesh(
    combined_ds['time'], combined_ds['range'], 10*np.log10(combined_ds['LDR'].isel(node=0)).T,
    shading='nearest',
    vmin=-30, vmax=0,
    cmap=cmc.roma_r
)
axes[0].set_title(f'LDR node 0')
fig.colorbar(pcmesh1, ax=axes[0], label=f'LDR node {0}')

# Middle subplot: LDR from lv1.nc
pcmesh2 = axes[1].pcolormesh(
    ldr['time'], ldr['range'], ldr.T,
    shading='nearest',
    vmin=-30, vmax=0,
    cmap=cmc.roma_r
)
axes[1].set_title('LDR lv1')
fig.colorbar(pcmesh2, ax=axes[1], label='LDR')

# Bottom subplot: Difference (LDR - LDR)
diff = ldr - 10*np.log10(combined_ds['LDR'].isel(node=0))
mean = diff.mean().values  # compute mean once before plotting
pcmesh3 = axes[2].pcolormesh(
    ldr['time'], ldr['range'], diff.T,
    shading='nearest',
    vmin=-5, vmax=5,
    cmap=cmc.vik
)
axes[2].set_title('Difference: lv1 LDR - peakTree LDR (node 0)')
fig.colorbar(pcmesh3, ax=axes[2], label='Difference')

# Shared x-axis formatting
for ax in axes:
    ax.set_ylabel('Range [m]')
    ax.xaxis.set_major_locator(matplotlib.dates.MinuteLocator(interval=10))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter('%H:%M'))
    ax.set_ylim(0, 6000)

# Annotate mean on the bottom subplot
fig.text(0.99, 0.95, f"mean {mean:.3f}", 
         horizontalalignment='right', transform=axes[2].transAxes)

fig.suptitle(file_ref_nc.name, fontsize=12, y=0.95)

fig.tight_layout(rect=[0, 0, 1, 0.97])  # adjust for suptitle if present
outname = f"{file_lv0.stem}_comparison_lv1_pT_LDR.png"
fig.savefig(outname, dpi=200)

# %%




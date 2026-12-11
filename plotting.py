from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs


def show_results(basic_dir, advanced_dir):
    images = (
        ("Fuelburn_route.png", "Fuel burn (LHR–BOS)"),
        ("Ozone.png", "Ozone"),
        ("PM.png", "PM2.5"),
        ("Contrails_monthly.png", "Monthly contrails"),
    )
    for folder, title in [(basic_dir, "Basic"), (advanced_dir, "Advanced")]:
        for filename, label in images:
            fig, ax = plt.subplots(num=f"{title} - {label}", figsize=(10, 5))
            fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
            ax.imshow(plt.imread(folder / filename))
            ax.set_axis_off()
    plt.show()


def plot_fuelburn(grid_kg_km2, path):
    """Save the global fuel map and a closer view of the route."""
    fig, ax = plt.subplots(figsize=(10, 5), subplot_kw={"projection": ccrs.PlateCarree()})
    data = np.ma.masked_equal(grid_kg_km2, 0)
    im = ax.pcolormesh(np.arange(-180, 181), np.arange(-90, 91), data, cmap="viridis")
    ax.set_global()
    ax.coastlines(resolution="110m", linewidth=0.5)
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", pad=0.05, shrink=0.7)
    cb.set_label("Annual fuel burn (kg km$^{-2}$)")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    ax.set_extent([-80, 8, 37, 60], crs=ccrs.PlateCarree())
    ax.set_title("Annual cruise fuel burn between London Heathrow and Boston Logan")
    fig.savefig(Path(path).with_name("Fuelburn_route.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sfc_cs(grid_data, plot_data, label: str = 'Data'):
    # From spec appendix C. Set the colours as each face is drawn so they match at the dateline.
    cs_lons = grid_data['lon'].values
    cs_lats = grid_data['lat'].values
    f, ax = plt.subplots(1, 1, figsize=(10, 6), subplot_kw={'projection': ccrs.PlateCarree()})
    limit = np.max(np.abs(plot_data))
    im_vec = []
    for i_f in range(6):
        im = ax.pcolormesh(cs_lons[i_f, ...], cs_lats[i_f, ...], plot_data[i_f, ...],
                           cmap='RdBu_r', vmin=-limit, vmax=limit)
        im_vec.append(im)
    cb = plt.colorbar(im, ax=ax, orientation='horizontal', pad=0.05, shrink=0.7)
    cb.set_label(label)
    ax.coastlines()
    return f, ax, im_vec, cb

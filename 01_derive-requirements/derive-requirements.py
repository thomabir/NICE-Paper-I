import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.notebook import tqdm
from scipy import signal
from scipy.fft import fftshift, fftfreq
from scipy.interpolate import interp1d
import os


cwd = os.getcwd()
import lifesim
from lifesim.util.radiation import black_body
from inlifesim.spectra import create_pink_psd
from inlifesim.statistics import draw_fourier_noise
from inlifesim.signal import planet_signal
from inlifesim.util import get_wl_bins_const_spec_res, temp2freq_fft

os.chdir(cwd)


plt.rcParams.update(
    {
        "figure.autolayout": True,
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "lines.linewidth": 1.0,
        "savefig.bbox": "tight",  # Tight bounding box for saved figures
        "font.family": "sans-serif",
        "font.serif": ["Libertinus Serif"],
        "font.sans-serif": ["Fira Sans"],
    }
)

plotpath = "plots/"
if not os.path.exists(plotpath):
    os.makedirs(plotpath)

null_depth_options = {
    "distance_s": 12.6,
    "int_time": 37 * 24 * 60 * 60,
    "temp_s": 5778.0,
    "radius_s": 1.0,
    "lat_s": 0.78,
    "z": 3.0,
    "lifesim_config": "inputs/CONFIG_251104.yaml",
}
null_depth_options["angsep"] = 1 / null_depth_options["distance_s"]

# create bus
bus = lifesim.Bus()

instrument_base = lifesim.Instrument(name="inst_base")
bus.add_module(instrument_base)

transm = lifesim.TransmissionMap(name="transm")
bus.add_module(transm)

exo = lifesim.PhotonNoiseExozodi(name="exo")
bus.add_module(exo)
local = lifesim.PhotonNoiseLocalzodi(name="local")
bus.add_module(local)
star = lifesim.PhotonNoiseStar(name="star")
bus.add_module(star)

# connect all modules
bus.connect(("inst_base", "transm"))
bus.connect(("inst_base", "exo"))
bus.connect(("inst_base", "local"))
bus.connect(("inst_base", "star"))

bus.connect(("star", "transm"))

bus.build_from_config(null_depth_options["lifesim_config"])
bus.data.options.array["n_sampling_multiplier"] = 6
bus.data.options.array["image_size_multiplier"] = 2
instrument_base.apply_options()

data = pd.read_csv("inputs/Earth_PRTunits_10pc.txt", header=None, sep="\s+")


lam_PRT = data[0].values * u.micron
f_PRT = data[1].values * u.erg / u.cm**2 / u.s / u.Hz
f_lifesim = f_PRT.to(
    u.photon / u.m**2 / u.s / u.micron, equivalencies=u.spectral_density(lam_PRT)
)

f_lifesim = f_lifesim.to(u.photon / u.s / u.meter**3)
lam_lifesim = lam_PRT.to(u.meter)

# scale planet flux to distance
f_lifesim *= (10 / null_depth_options["distance_s"]) ** 2

flux_planet_spectrum = [lam_lifesim, f_lifesim]

# create the reference observation to retrieve the exo- and local-zodi noise terms and the reference snr spectrum
spectrum, flux_planet, noise = instrument_base.get_spectrum(
    temp_s=null_depth_options["temp_s"],
    radius_s=null_depth_options["radius_s"],
    distance_s=null_depth_options["distance_s"],
    lat_s=null_depth_options["lat_s"],
    z=null_depth_options["z"],
    angsep=null_depth_options["angsep"],
    flux_planet_spectrum=flux_planet_spectrum,
    integration_time=null_depth_options["int_time"],
    safe_mode=True,
)

# calculate the stellar leakage term for a set of varying on-axis null depths
null_depths = np.logspace(-8, -1, 1000)
snr_grid = np.zeros((len(spectrum[0]), len(null_depths)))
for i, nd in enumerate(tqdm(null_depths)):
    sl_leak = star.noise_star(None, null_depth=np.full_like(spectrum[0], nd))
    # save the ratio between the snr under the non-zero nul-depth and the snr under ideal nulling
    noise_new = (noise[1][0] + noise[2][0] + sl_leak) * null_depth_options[
        "int_time"
    ] * bus.data.inst["eff_tot"] * 2 + flux_planet * 2
    snr_new = flux_planet / np.sqrt(noise_new)
    snr_grid[:, i] = snr_new / spectrum[1]

# plot the snr grid as a function of wavelength and null-depth

x_centers = spectrum[0] * 1e6  # convert to micron
y_centers = null_depths

# Ensure data orientation: pcolormesh expects data shape (ny, nx)
if snr_grid.shape == (len(x_centers), len(y_centers)):
    data = snr_grid.T
elif snr_grid.shape == (len(y_centers), len(x_centers)):
    data = snr_grid
else:
    raise ValueError("Unexpected snr_grid shape relative to spectrum and null_depths")

# X edges (linear spacing) from midpoints
dx = np.diff(x_centers)
x_edges = np.empty(len(x_centers) + 1)
x_edges[1:-1] = (x_centers[:-1] + x_centers[1:]) / 2
x_edges[0] = x_centers[0] - dx[0] / 2
x_edges[-1] = x_centers[-1] + dx[-1] / 2

# Y edges (log spacing)
y_edges = np.logspace(
    np.log10(y_centers[0]), np.log10(y_centers[-1]), len(y_centers) + 1
)


#
# Plot: SNR degradation
#

# interpolate to find the null-depth at which the snr ratio reaches 0.9 for each wavelength
null_depths_09 = np.zeros(len(spectrum[0]))
for i in range(len(spectrum[0])):
    f_interp = interp1d(
        snr_grid[i, :],
        null_depths,
        kind="linear",
        bounds_error=False,
        fill_value="extrapolate",
    )
    null_depths_09[i] = f_interp(0.9)


# the same for the 90% SNR null depth
# this returns the total null depth, defined by the stellar leakage over the stellar flux
sl_leak = star.noise_star(None, null_depth=null_depths_09)

nd_deriv_res_sl_09 = sl_leak / (
    black_body(
        bins=bus.data.inst["wl_bins"],
        width=bus.data.inst["wl_bin_widths"],
        temp=bus.data.single["temp_s"],
        radius=bus.data.single["radius_s"],
        distance=bus.data.single["distance_s"],
        mode="star",
    )
    * bus.data.inst["telescope_area"]
)

# select a reference wl, and calculate ratio at that wavelength
ref_wl = 8e-6
ref_idx = np.argmin(np.abs(spectrum[0] - ref_wl))


## add a subplot to explain the definition of the null depth

hfov = 0.001  # in arcsec
alpha = np.linspace(-hfov * 4.84814e-6, hfov * 4.84814e-6, 1001)
L = 10
wl_bins = 10e-6
null_depth = 0
ratio = 6
beta = 0

stellar_radius = 0.00465 / 12.6  # sun size at 12.6 pc

null_depth = 0
visibility = (1 - null_depth) / (1 + null_depth)

tm3 = (
    (np.sin(2 * np.pi * L * alpha / wl_bins) ** 2)
    * (np.cos(2 * ratio * np.pi * L * beta / wl_bins - np.pi / 4) ** 2)
) * visibility + (1 - visibility) / 2

null_depth = 1e-5
visibility = (1 - null_depth) / (1 + null_depth)
tm3_nd = (
    (np.sin(2 * np.pi * L * alpha / wl_bins) ** 2)
    * (np.cos(2 * ratio * np.pi * L * beta / wl_bins - np.pi / 4) ** 2)
) * visibility + (1 - visibility) / 2


spectrum[0][50]

fig, axs = plt.subplots(1, 2, figsize=(2.5 + 3, 2.5))

ax = axs[0]
ax.plot(alpha * 206265 * 1000, tm3_nd, color="k", ls="-", label="Perturbed null")
ax.plot(alpha * 206265 * 1000, tm3, color="k", ls="--", label="Ideal null")
ax.axvspan(
    -stellar_radius * 1000, stellar_radius * 1000, color="tab:orange", alpha=0.15
)
ax.text(0, 2e-4, "Stellar disk", color="tab:orange", ha="center", va="top", fontsize=8)
ax.set_xlabel("On-sky angle (mas)")
ax.set_ylabel("Transmission")
ax.set_yscale("log")
ax.set_xlim(-hfov * 1000, hfov * 1000)
ax.set_ylim(1e-7, 5e-3)
ax.set_xticks([-hfov * 1000, -hfov / 2 * 1000, 0, hfov / 2 * 1000, hfov * 1000])
ax.legend(frameon=True)
# plt.savefig('transmission_explanation.pdf', bbox_inches='tight')
# plt.show()


# plt.savefig('dc_null_depth.pdf', bbox_inches='tight')

# this is what the on-axis null-depth over the snr ratio looks like

# fig, ax = plt.subplots(figsize=(3,2.5))
ax = axs[1]
snr = snr_grid[70, :]
print(spectrum[0][70])
snr_loss_percent = (1 - snr) * 100
ax.semilogx(null_depths, -snr_loss_percent, c="k")

# a requirement line at 10% snr loss, meeting the plotted curve, then going down vertically to read off the on-axis null-depth requirement
snr_req = -10  # percent
nd_req = interp1d(
    -snr_loss_percent,
    null_depths,
    kind="linear",
    bounds_error=False,
    fill_value="extrapolate",
)(snr_req)
print(f"On-axis null depth requirement at 10% SNR loss: {nd_req:.2e}")
ax.hlines(-10, null_depths[0], nd_req, colors="tab:blue", linestyles=":")
ax.vlines(nd_req, ymin=-100, ymax=snr_req, colors="tab:blue", linestyles=":")
ax.text(3e-5, -10, "Requirement", color="tab:blue", va="center")
# filled circule at the requirement point
ax.plot(nd_req, snr_req, "o", color="tab:blue", markersize=5)

# add minor y ticks at every 10%
ax.yaxis.set_minor_locator(plt.MultipleLocator(10))
# add minor x ticks at every factor of 10 (i.e 1e-7, 1e-6, 1e-5 ...) with no subdivisions in between and no labels
ax.xaxis.set_minor_locator(plt.LogLocator(base=10.0, subs=[], numticks=10))
ax.xaxis.set_minor_formatter(plt.NullFormatter())

# ax.xaxis.set_inverted(True)
ax.set_xlabel("On-axis null depth")
ax.set_ylabel("SNR degradation (%)")
ax.set_xlim(1e-8, 1e-1)
ax.set_ylim(-100, 5)
plt.subplots_adjust(wspace=0.6)
plt.savefig(os.path.join(plotpath, "nice1_derive-on-axis-req.pdf"), bbox_inches="tight")


# export null depth requrirement vs wavelength as csv
df = pd.DataFrame(
    {"Wavelength (m)": spectrum[0], "On-axis null depth requirement": null_depths_09}
)
df.to_csv("null-depth-requirement.csv", index=False)


t_total = 10 * 24 * 60 * 60  # total observation time
n_sampling_total = 10001  # total number of samples
time = np.linspace(0, t_total, n_sampling_total)
fs = n_sampling_total / t_total  # sampling frequency

# From Dannert PhD thesis (2025)
dp_rms = 3.7e-4  # phase rms
da_rms = 3.7e-4  # amplitude rms
period_bin = [100 * 60, 50 * 60]

# create power spectral densities according to PhD thesis of F.A. Dannert (2025)
psd_p, _, _ = create_pink_psd(
    t_total=t_total,
    n_sampling_total=n_sampling_total,
    rms=dp_rms,
    num_a=2,
    period_bin=period_bin,
)

psd_a, _, _ = create_pink_psd(
    t_total=t_total,
    n_sampling_total=n_sampling_total,
    rms=da_rms,
    num_a=2,
    period_bin=period_bin,
)

# draw perturbation time series
dp, _ = draw_fourier_noise(
    psd=psd_p[0],
    n_sampling_total=n_sampling_total,
    t_total=t_total,
    n_draws=1,
    n_outputs=2,
)

da, _ = draw_fourier_noise(
    psd=psd_a[0],
    n_sampling_total=n_sampling_total,
    t_total=t_total,
    n_draws=1,
    n_outputs=2,
)


def get_null_inst(da, dp):
    """
    Calculate the instantaneous null depth from amplitude and phase perturbations.
    """
    # the on-axis null depth based on the single bracewell transfer matrix
    return (
        0.25
        * (np.abs((1 + da[0]) * np.exp(1j * dp[0]) - (1 + da[1]) * np.exp(1j * dp[1])))
        ** 2
    )


null = get_null_inst(da[:, 0, :], dp[:, 0, :])
f, Pxx_den = signal.periodogram(null, fs, "flattop", scaling="density")


sd_lims = np.array((170, 330)) * 1e-6  # in Hz
idx_lims = np.array(
    (np.argmin(np.abs(f - sd_lims[0])), np.argmin(np.abs(f - sd_lims[1])))
)
rms_final = np.mean(np.sqrt(Pxx_den[idx_lims[0] : idx_lims[1]])) * np.sqrt(
    sd_lims[1] - sd_lims[0]
)
print("Final RMS in SD band: ", rms_final)

setup_template = {
    "t_int": 24 * 60 * 60,  # total integration time for template}
    "baseline": 14.5,  # nulling baseline in m
    "wl_ref": 10e-6,  # reference wavelength for this analysis
    "earth-twin": {
        "distance_s": 10,
        "radius_s": 1.0,
        "radius_p": 1.0,
        "sep_p": 1.0,
    },
    # many of these parameters are not used in the template creation, but kept for consistency
    "dbw": {
        "spec_res": 100.0,
        "t_exp": 60 * 10,
        "wl_min": 4.0,
        "wl_max": 18.5,
        "ratio": 6,
    },
}


def get_n_sampling(t_rot, t_exp, t_total):
    t_exp = t_rot / np.ceil(t_rot / t_exp)
    if int(np.round(t_rot / t_exp)) % 2 == 0:
        t_exp = t_rot / (int(np.round(t_rot / t_exp)) + 1)

    # resulting numbers of samples
    n_sampling_total = int(np.round(t_total / t_exp))

    return n_sampling_total


def get_template_ft(t_int, sep_p, dist, dbw, bl, return_template=False):
    n_sampling_total = get_n_sampling(t_int, dbw["t_exp"], t_int)
    wl_bins, wl_bin_widths, wl_bin_edges = get_wl_bins_const_spec_res(
        wl_min=dbw["wl_min"], wl_max=dbw["wl_max"], spec_res=dbw["spec_res"]
    )
    col_pos = np.array(
        (
            (-bl / 2, -bl * dbw["ratio"] / 2),
            (-bl / 2, bl * dbw["ratio"] / 2),
            (bl / 2, -bl * dbw["ratio"] / 2),
            (bl / 2, bl * dbw["ratio"] / 2),
        )
    )

    bl = np.array(
        (
            np.subtract.outer(col_pos[:, 0], col_pos[:, 0]).T,
            np.subtract.outer(col_pos[:, 1], col_pos[:, 1]).T,
        )
    )

    planet_template_nchop, _, _, planet_template_chop, _, _ = planet_signal(
        separation_planet=sep_p,
        dist_star=dist,
        t_exp=dbw["t_exp"],
        t_total=t_int,
        t_rot=t_int,
        n_sampling_rot=n_sampling_total,
        n_sampling_total=n_sampling_total,
        flux_planet=np.ones(len(wl_bins)),
        A=np.ones(4),
        phi=np.array((0, np.pi / 2, np.pi, 3 * np.pi / 2)),
        phi_r=-np.array((0, np.pi / 2, np.pi, 3 * np.pi / 2)),
        wl_bins=wl_bins,
        bl=bl,
        num_a=4,
        simultaneous_chopping=True,
    )

    # note to self: temp2freq_fft is already fftshifted!
    temp_ft = np.abs(temp2freq_fft(planet_template_chop) ** 2)
    freqs = fftshift(fftfreq(temp_ft.shape[-1], d=dbw["t_exp"]))

    if return_template:
        return (freqs, temp_ft, planet_template_chop)
    else:
        return (freqs, temp_ft)


freq, temp = get_template_ft(
    t_int=setup_template["t_int"],
    sep_p=setup_template["earth-twin"]["sep_p"],
    dist=setup_template["earth-twin"]["distance_s"],
    dbw=setup_template["dbw"],
    bl=setup_template["baseline"],
)

wl_bins, _, _ = get_wl_bins_const_spec_res(
    wl_min=setup_template["dbw"]["wl_min"],
    wl_max=setup_template["dbw"]["wl_max"],
    spec_res=setup_template["dbw"]["spec_res"],
)
idx = np.argmin(np.abs(wl_bins - setup_template["wl_ref"]))



ref_wl = 10e-6
ref_idx = np.argmin(np.abs(spectrum[0] - ref_wl))
idx_derivative = 2  # select which derivative to plot

fig, ax = plt.subplots(figsize=(3, 2))

ax2 = ax.twinx()
planet_filter = temp[idx,] / np.max(temp[idx,]) * 2
planet_filter[freq < 0] = 0  # don't show negative frequencies
bar_width = freq[1] - freq[0]
ax2.bar(freq * 1e6, planet_filter, width=bar_width * 1e6, color="tab:orange", alpha=0.6)
ax2.set_yticks([])
ax2.set_ylim(-0.05, 2.5)
ax2.set_ylabel("Planet signal (a.u.)", color="tab:orange")

ax.plot(
    sd_lims * 1e6, [rms_final, rms_final], c="k", label="Requirement", linewidth=1.5
)
ax.set_yscale("log")
ax.set_xlim(-30, 400)
ax.set_ylim(1e-7, 1e-5)

ax.set_zorder(2)
ax.patch.set_visible(False)

ax.set_xlabel("Frequency (µHz)")
ax.set_ylabel("Null depth requirement\n(RMS)")

plt.savefig(os.path.join(plotpath, "nice1_stability_req.pdf"), bbox_inches="tight")

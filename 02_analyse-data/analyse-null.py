import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from scipy.signal import sosfiltfilt, butter, welch

# set plot style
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
        "lines.markersize": 3,
        "savefig.bbox": "tight",  # Tight bounding box for saved figures
        "font.family": "sans-serif",
        "font.serif": ["Libertinus Serif"],
        "font.sans-serif": ["Fira Sans"],
    }
)

# textwidth
textwidth = 6.5  # inches

def lighten_color(color, amount=0.5):
    """
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])

# colors
# req_color = "C3"
req_color = "black"
# meas_color = "C0"
meas_color = "C1"
meas_color_light = lighten_color(meas_color, 0.2)


plot_dir = "plots_paper/"
if not os.path.exists(plot_dir):
    os.makedirs(plot_dir)

def null_from_shears(x1=None, y1=None, x2=None, y2=None, w0=None):
    # assume i1, i2 are equal and 1 before fiber
    # calculate i1, i2 after fiber from shears
    # calculate intensity mismatch and null from there

    # remove starting point (assume optimised)
    x1 = x1 - x1[0]
    x2 = x2 - x2[0]
    y1 = y1 - y1[0]
    y2 = y2 - y2[0]
    r1 = np.sqrt(x1**2 + y1**2)  # distance from fiber center
    r2 = np.sqrt(x2**2 + y2**2)  # distance from fiber center

    # calculate effect of shears on intensity
    i1 = np.exp(-r1**2/w0**2)
    i2 = np.exp(-r2**2/w0**2)

    # calculate intensity mismatch
    deltaI = (i1 - i2) / (i1 + i2)
    null_deltaI = 0.25 * deltaI**2  # null depth from intensity mismatch
    return null_deltaI

# Null measurement: time series filtered, time series zoomed unfiltered, PSD.
def generate_plots():

    wl_meas = 4.7e-6  # Wavelength (m)

    # null data from camera
    df = pd.read_csv("data_reduced/Null.csv")
    t_null = df["Time (s)"].values
    null = df["Null depth (unitless)"].values

    # i1 and i2 from camera
    df = pd.read_csv("data_reduced/I1.csv")
    t_i1 = df["Time (s)"].values
    i1_sci = df["Intensity (detector counts)"].values

    df = pd.read_csv("data_reduced/I2.csv")
    t_i2 = df["Time (s)"].values
    i2_sci = df["Intensity (detector counts)"].values

    # ethercat data
    df = pd.read_csv("data_reduced/ethercat.csv")
    t_ecat = df["Time (s)"].values
    opd = df["OPD (m)"].values
    x1 = df["X1 (m)"].values
    y1 = df["Y1 (m)"].values
    i1 = df["I1 (a.u.)"].values
    x2 = df["X2 (m)"].values
    y2 = df["Y2 (m)"].values
    i2 = df["I2 (a.u.)"].values
    dl_meas = df["DL meas (m)"].values
    fs_ecat = 1 / (150e-6)

    # shift so the timebase is shared
    # the delay is found roughly by eye, can be tuned with cross-correlation
    t_ecat = t_ecat - 1.5 

    # restrict time from t0 to t1
    t0 = 0.0  # start time in seconds
    t1 = 25.0  # end time in seconds
    mask_null = (t_null >= t0) & (t_null <= t1)
    t_null = t_null[mask_null]
    null = null[mask_null]

    mask_ecat = (t_ecat >= t0) & (t_ecat <= t1)
    t_ecat = t_ecat[mask_ecat]
    opd = opd[mask_ecat]
    x1 = x1[mask_ecat]
    y1 = y1[mask_ecat]
    i1 = i1[mask_ecat]
    x2 = x2[mask_ecat]
    y2 = y2[mask_ecat]
    i2 = i2[mask_ecat]
    dl_meas = dl_meas[mask_ecat]


    t_diff = np.diff(t_null)
    fs = 1 / np.mean(t_diff)  # Sampling frequency

    # two plots next to each other
    fig, axs = plt.subplots(1, 2, figsize=(textwidth, 2.5), sharey=False)

    # 1. Filtered time series of null depth
    sos = butter(4, 10, fs=fs, output="sos")
    null_filt = sosfiltfilt(sos, null)
    axs[0].plot(t_null, null, label="Measurement (unfiltered)", color=meas_color_light)
    axs[0].plot(t_null, null_filt, label="Measurement (10 Hz low-passed)", color=meas_color)
    axs[0].plot(t_null, np.ones_like(t_null) * 1.5e-5, label="Requirement", color=req_color)
    axs[0].set_xlabel("Time (s)")
    axs[0].set_ylabel("Null depth")
    axs[0].set_xlim([t0, t1])
    axs[0].legend(frameon=False)

    # 2. Power spectral density of null depth
    f, Pxx = welch(null, fs=fs, nperseg=2**11, scaling="density")
    Pxx = np.sqrt(Pxx)  # Convert to amplitude/sqrt(Hz)

    axs[1].loglog(f, Pxx, label="Measurement (unfiltered)", color=meas_color)
    axs[1].set_xlabel("Frequency (Hz)")
    axs[1].set_ylabel("Null depth ASD (1/sqrtHz)")
    axs[1].set_xlim([1, 1000])
    axs[1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(plot_dir + "nice1_null-depth.pdf")

    # plot null spectral density vs contributions from different sources
    opd = opd-np.mean(opd)  # remove mean OPD
    null_opd = 0.25 * (2*np.pi*opd/wl_meas)**2
    f_ecat, P_null_opd = welch(null_opd, fs=fs_ecat, nperseg=2**11, scaling="density")
    P_null_opd = np.sqrt(P_null_opd)  # Convert to amplitude/sqrt(Hz)

    w0 = 4e-3 # beam radius at fiber collimator entrance, m
    null_deltaI = null_from_shears(x1=x1, y1=y1, x2=x2, y2=y2, w0=0.004)  # w0 is the beam radius at the fiber collimator entrance
    _, P_null_deltaI = welch(null_deltaI, fs=fs_ecat, nperseg=2**11, scaling="density")
    P_null_deltaI = np.sqrt(P_null_deltaI)  # Convert to amplitude/sqrt(Hz)

    fig, ax = plt.subplots(figsize=(0.7*textwidth, 2.5))
    ax.loglog(f, Pxx, label="Null depth", color=meas_color, linewidth=0.6)
    ax.loglog(f_ecat, P_null_opd, label="OPD contribution", color="C2", linewidth=0.6)
    # ax.loglog(f_ecat, P_null_deltaI, label="Shear contribution", color="C3", linewidth=0.6)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Null depth ASD (1/sqrtHz)")
    # ax.set_xlim([10, 1000])
    ax.legend(frameon=False)
    plt.savefig(plot_dir + "supp_null-contributions.pdf")

    # plot measured shears on 4 plots vertical
    fig, axs = plt.subplots(4, 1, figsize=(textwidth, 4), sharex=True)
    axs[0].plot(t_ecat, x1 * 1e6, label="X1", color=meas_color)
    axs[1].plot(t_ecat, y1 * 1e6, label="Y1", color=meas_color)
    axs[2].plot(t_ecat, x2 * 1e6, label="X2", color=meas_color)
    axs[3].plot(t_ecat, y2 * 1e6, label="Y2", color=meas_color)
    axs[0].set_ylabel("X1 shear (µm)")
    axs[1].set_ylabel("Y1 shear (µm)")
    axs[2].set_ylabel("X2 shear (µm)")
    axs[3].set_ylabel("Y2 shear (µm)")
    axs[3].set_xlabel("Time (s)")
    axs[3].set_xlim([t0, t1])
    plt.savefig(plot_dir + "supp_shears_full.pdf")

    # calculate null statistics
    mean_null_meas = np.mean(null)

    # comparison with requirements
    df = pd.read_csv("null-depth-requirement.csv")
    wl_req = df["Wavelength (m)"].values
    mean_null_req = df["On-axis null depth requirement"].values
    fig, ax = plt.subplots(figsize=(textwidth*0.4, 2.0))
    ax.semilogy(wl_req * 1e6, mean_null_req, label="Requirement", color=req_color)
    ax.plot(wl_meas * 1e6, mean_null_meas, 'o', label="Measurement", color=meas_color)
    # ax.semilogy(wl_req * 1e6, mean_null_meas * (wl_meas / wl_req)**2, linestyle="--", label="Scaled measurement", color=meas_color)
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Mean null depth")
    ax.set_xlim([4,18.5])
    ax.set_ylim([4e-6, 2e-4])
    ax.locator_params(nbins=10, axis='x')
    ax.legend(frameon=True)
    plt.savefig(plot_dir + "nice1_mean-null_req-vs-meas.pdf")

    # calculate contributions to null depth

    # plot sci intensities
    fig, ax = plt.subplots(figsize=(textwidth*0.5, 2.5))
    ax.plot(t_i1, i1_sci, label="I1", color="C0")
    ax.plot(t_i2, i2_sci, label="I2", color="C1")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Intensity (detector counts)")
    ax.legend(frameon=False)
    plt.savefig(plot_dir + "supp_sci-intensities.pdf")

    # sci power spectral density
    fs_i1 = 1 / np.mean(np.diff(t_i1))  # Sampling frequency
    f_i1, P_i1 = welch(i1_sci, fs=fs_i1, nperseg=2**11, scaling="density")
    P_i1 = np.sqrt(P_i1)  # Convert to amplitude/sqrt(Hz)
    fs_i2 = 1 / np.mean(np.diff(t_i2))  # Sampling frequency
    f_i2, P_i2 = welch(i2_sci, fs=fs_i2, nperseg=2**11, scaling="density")
    P_i2 = np.sqrt(P_i2)  # Convert to amplitude/sqrt(Hz)
    fig, ax = plt.subplots(figsize=(textwidth*0.8, 2.5))
    ax.loglog(f_i1, P_i1, label="I1", color="C0")
    ax.loglog(f_i2, P_i2, label="I2", color="C1")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Science laser PSD (counts/sqrtHz)")
    ax.set_xlim([1, 1000])
    ax.legend(frameon=False)
    plt.savefig(plot_dir + "supp_sci-intensities-psd.pdf")

    # same, but filter sci intensities to 10 Hz
    sos = butter(4, 10, fs=fs, output="sos")
    i1_sci_filt = sosfiltfilt(sos, i1_sci, padtype=None)
    i2_sci_filt = sosfiltfilt(sos, i2_sci, padtype=None)
    fig, ax = plt.subplots(figsize=(textwidth*0.5, 2.5))
    ax.plot(t_i1, i1_sci_filt, label="I1", color="C0")
    ax.plot(t_i2, i2_sci_filt, label="I2", color="C1")
    ax.set_xlim(1, 30)
    ax.set_ylim(1200, 1300)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Intensity (detector counts)")
    ax.legend(frameon=False)
    plt.savefig(plot_dir + "supp_sci-intensities-filt.pdf")

    # rolling RMS of opd
    opd2 = opd**2
    window_size = int(fs_ecat * 1.0)  # 1 second
    window = np.ones(window_size) / window_size
    opd2_mean = np.convolve(opd2, window, mode='same')
    opd_rms = np.sqrt(opd2_mean)

    # opd over time alone
    fig, ax = plt.subplots(figsize=(textwidth*0.5, 2.5))
    ax.plot(t_ecat, opd * 1e9, label="Measured OPD", color=meas_color, alpha=0.4)
    ax.axhline(2.5, label="RMS requirement", color=req_color)
    ax.plot(t_ecat, opd_rms * 1e9, label="OPD RMS (1 s window)", color=meas_color)
    ax.set_ylabel("Metrology OPD (nm)")
    ax.set_xlim([t0, t1])
    ax.set_xlabel("Time (s)")
    # legend bottom, no transparecy
    ax.legend(loc='lower center', framealpha=1)
    plt.savefig(plot_dir + "supp_opd-time.pdf")

    # opd over time + power spectral density
    sos = butter(4, 10, fs=fs_ecat, output="sos")
    opd_filt = sosfiltfilt(sos, opd, padtype=None)
    fig, axs = plt.subplots(1, 2, figsize=(textwidth, 2.5), sharey=False)
    axs[0].plot(t_ecat, opd * 1e9, label="Measured OPD", color=meas_color, alpha=0.4)
    axs[0].plot(t_ecat, opd_rms * 1e9, label="OPD RMS (1 s window)", color=meas_color)
    # axs[0].plot(t_ecat, opd_filt * 1e9, label="OPD (10 Hz low-passed)", color=meas_color)
    axs[0].axhline(2.5, label="RMS requirement", color=req_color)
    
    axs[0].set_ylabel("Metrology OPD (nm)")
    axs[0].set_xlim([t0, t1])
    axs[0].set_xlabel("Time (s)")
    axs[0].legend()
    f_opd, P_opd = welch(opd, fs=fs_ecat, nperseg=2**13, scaling="density")
    P_opd = np.sqrt(P_opd)  # Convert to amplitude/sqrt(Hz)
    axs[1].loglog(f_opd, P_opd, label="OPD (unfiltered)", color=meas_color)
    axs[1].set_xlabel("Frequency (Hz)")
    axs[1].set_ylabel("OPD spectrum (m/sqrtHz)")
    axs[1].set_xlim([1, 1000])
    plt.savefig(plot_dir + "supp_opd.pdf")
    

    # plot
    fig, ax = plt.subplots(figsize=(textwidth*0.4, 2.0))
    ax.axhline(2.5, label="Requirement", color=req_color)
    ax.plot(t_ecat, opd_rms * 1e9, label="Measured (1 s window)", color=meas_color)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("OPD RMS (nm)")
    ax.set_xlim([t0, t1])
    ax.set_ylim([0,3])
    ax.legend(frameon=False)
    plt.savefig(plot_dir + "supp_opd-rms-req.pdf")

    # Two y-axes on same plot
    # left axis: filtered null over time
    # right axis: filtered delay-line pos over time
    dl_meas = dl_meas - dl_meas[0]  # remove mean
    dl_meas_filt = sosfiltfilt(sos, dl_meas, padtype=None)

    fig, ax1 = plt.subplots(figsize=(textwidth*0.5, 2.5))
    ax1.plot(t_null, null_filt, label="Null depth (10 Hz low-passed)", color=meas_color)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Null depth", color=meas_color)
    ax1.tick_params(axis='y', labelcolor=meas_color)
    ax1.set_xlim([t0, t1])
    ax2 = ax1.twinx()
    ax2.plot(t_ecat, dl_meas_filt*1e9, label="Delay line position", color="C1")
    ax2.set_ylabel("Delay line position (nm)", color="C1")
    ax2.tick_params(axis='y', labelcolor="C1")
    plt.savefig(plot_dir + "supp_null-vs-dl.pdf")

    # def rolling_rms(x, N):
    #     xc = np.cumsum(abs(x)**2)
    #     return np.sqrt((xc[N:] - xc[:-N]) / N)

    # # OPD RMS over time (sliding window)
    # window_size = int(fs_ecat * 1.0)  # 1 second
    # fig, ax = plt.subplots(figsize=(textwidth*0.5, 2.5))
    # opd_rms = rolling_rms(opd, window_size)
    # ax.plot(t_ecat, opd_rms * 1e9, label="OPD RMS (1 s window)", color=meas_color)
    # ax.set_xlabel("Time (s)")
    # ax.set_ylabel("OPD RMS (nm)")
    # ax.set_xlim([t0, t1])
    # plt.savefig(plot_dir + "opd-rms.pdf")

    # Derive numbers during stable period
    # mean null depth between t1 and t2
    t1 = 0.0
    t2 = 25.0
    mask_mean = (t_null >= t1) & (t_null <= t2)
    mean_null = np.mean(null[mask_mean])
    std_null = np.std(null[mask_mean])
    print(f"Mean null depth between {t1} s and {t2} s: {mean_null:.2e} ± {std_null:.2e}")

    # OPD: low-pass 1 kHz
    sos_1k = butter(4, 1000, fs=fs_ecat, output="sos")
    opd_1k = sosfiltfilt(sos_1k, opd, padtype=None)
    mask_mean_opd = (t_ecat >= t1) & (t_ecat <= t2)
    mean_opd = np.mean(opd_1k[mask_mean_opd])
    std_opd = np.std(opd_1k[mask_mean_opd])
    print(f"Mean OPD between {t1} s and {t2} s: {mean_opd*1e9:.2f} ± {std_opd*1e9:.2f} nm")

    # shear, full bandwidth
    shear_x1_ac = x1 - np.mean(x1)
    shear_y1_ac = y1 - np.mean(y1)
    shear_x2_ac = x2 - np.mean(x2)
    shear_y2_ac = y2 - np.mean(y2)
    shear_1_ac = np.sqrt(shear_x1_ac**2 + shear_y1_ac**2)
    shear_2_ac = np.sqrt(shear_x2_ac**2 + shear_y2_ac**2)
    shear_1_std = np.std(shear_1_ac[mask_mean_opd])
    shear_2_std = np.std(shear_2_ac[mask_mean_opd])
    print(f"Shear 1 std between {t1} s and {t2} s: {shear_1_std*1e6:.2f} µm")
    print(f"Shear 2 std between {t1} s and {t2} s: {shear_2_std*1e6:.2f} µm")

def derive_fast_dynamic_error_budget(wl=0, beam_radius=0, mean_null_req=0):

    N_top = 6  # number of competing top-level errors, for balancing in budget

    # OPD
    phi_mean = np.sqrt(4 * mean_null_req / N_top)  # mean phase mismatch, rad
    s_mean = wl * phi_mean / (2 * np.pi)  # mean OPD, m

    phi_std = np.sqrt(4 * mean_null_req / N_top)  # standard deviation of phase mismatch, rad
    s_std = wl * phi_std / (2 * np.pi)  # standard deviation of OPD, m

    delta_phi_sp_mean = np.sqrt(4 * 4 * mean_null_req / N_top)  # phase mismatch between s and p component, rad
    s_sp_mean = wl * delta_phi_sp_mean / (2 * np.pi)  # mean OPD between s and p component, m

    # Intensity mismatch
    deltaI_mean = np.sqrt(4 * mean_null_req / N_top)  # mean intensity mismatch, unitless
    deltaI_std = np.sqrt(4 * mean_null_req / N_top)  # standard deviation of intensity mismatch, unitless
    deltaI_sp_mean = np.sqrt(4 * 4 * mean_null_req / N_top)  # intensity mismatch between s and p component, unitless

    # Derived from intesity mismatch
    N_deltaI = 4  # number of competing intensity mismatch errors, for balancing in budget
    pointing_std = wl / (np.pi * beam_radius) * (2 / N_deltaI) ** (1 / 4) * deltaI_std ** (1 / 2)  # tip/tilt std, rad
    shear_std = beam_radius * (2 / N_deltaI) ** (1 / 4) * deltaI_std ** (1 / 2)  # shear std, m
    wavefront_temporal_std = 2 / np.sqrt(N_deltaI) * np.sqrt(deltaI_std) * wl / (2 * np.pi)  # wavefront error rms, unitless
    beam_intensity_std = 1 / np.sqrt(N_deltaI) * deltaI_std  # beam intensity mismatch, unitless

    print("Dynamic error budget (during entire observation)\n==========================")
    # print(f"Assumptions: central wavelength: {wl*1e6:.2f} µm, beam radius: {beam_radius*1e3:.2f} mm")
    print(f"mean null depth during observation: {mean_null_req:.1e}:")
    print(f"\topd_mean: {s_mean * 1e9:.2} nm")
    print(f"\topd_std: {s_std * 1e9:.2} nm")
    print(f"\tdeltaI_mean: {deltaI_mean * 1e2:.3} %")
    print(f"\tdeltaI_std: {deltaI_std * 1e2:.3} %")
    print(f"\t\tbeam_intensity_std: {beam_intensity_std * 1e2:.3} %")
    print(f"\t\twavefront_temporal_std: {wavefront_temporal_std * 1e9:.2} nm")
    print(f"\t\tpointing_std: {pointing_std * 1e6:.3} µrad")
    print(f"\t\tshear_std: {shear_std * 1e6:.4} µm")
    print(f"\tdeltaI_sp_mean: {deltaI_sp_mean * 1e2:.3} %")
    print(f"\topd_sp_mean: {s_sp_mean * 1e9:.3} nm")
    print("")

def plot_null_history():

    label_size = 7

    fig, ax = plt.subplots(figsize=(textwidth, 4.0))

    # plot requirement from csv
    data_dir = "null-history/"
    data = np.genfromtxt(data_dir + "null-depth-requirement.csv", delimiter=",", skip_header=1)
    wavelengths = data[:, 0]
    requirements = data[:, 1]
    ax.plot(wavelengths * 1e6, requirements, 'tab:orange', linewidth=4, alpha=0.5, label="NICE Requirement")

    # on-sky nulls
    df = pd.read_csv(data_dir + "on-sky-nulls.csv")
    wavelengths1 = df.iloc[:, 0].values
    wavelengths2 = df.iloc[:, 1].values
    best_nulls = df.iloc[:, 2].values
    refs = df.iloc[:, 3].str.strip('"').values
    for wl1, wl2, bn, ref in zip(wavelengths1, wavelengths2, best_nulls, refs):
        ax.hlines(bn, wl1 * 1e6, wl2 * 1e6, colors="tab:blue]", lw=4, label="On-sky" if wl1 == wavelengths1[0] else "")
        ax.text((wl1 + wl2)/2 * 1e6, float(bn)*1.25, ref, fontsize=label_size, ha='center', va='bottom')

    # narrowband nulls
    data = np.genfromtxt(data_dir + "narrowband-nulls.csv", delimiter=",", skip_header=1, dtype=None, encoding=None)
    wavelengths = np.array([row[0] for row in data])
    best_nulls = np.array([row[1] for row in data])
    refs = np.array([row[2].strip('"') for row in data])
    ax.scatter(wavelengths * 1e6, best_nulls, color="black")
    for x, y, s in zip(wavelengths * 1e6, best_nulls, refs):
        ax.text(x+0.2, y, s, fontsize=label_size, va='center')


    # broadband nulls
    data = np.genfromtxt(data_dir + "broadband-nulls.csv", delimiter=",", skip_header=1, dtype=None, encoding=None)
    wavelengths1 = np.array([row[0] for row in data])
    wavelengths2 = np.array([row[1] for row in data])
    best_nulls = np.array([row[2] for row in data])
    refs = np.array([row[3].strip('"') for row in data])
    for wl1, wl2, bn, ref in zip(wavelengths1, wavelengths2, best_nulls, refs):
        ax.hlines(bn, wl1 * 1e6, wl2 * 1e6, colors="black", lw=4, label="Testbed" if wl1 == wavelengths1[0] else "")
        ax.text(wl2 * 1e6 +0.1, bn, ref, fontsize=label_size, ha='left', va='center')

    # This work
    ax.scatter(4.7, 7.0e-6, color="tab:orange")
    ax.text(4.7+0.2, 7.0e-6, "Birbacher+2026 (NICE)", fontsize=8, va='center', color="tab:orange")


    # x ticks: every um. x labels: every 2 um
    ax.set_xticks(np.arange(0, 21, 1))
    ax.set_xticklabels([str(i) if i % 2 == 0 else "" for i in range(0, 21)])
    ax.set_yscale("log")
    ax.set_xlabel("Wavelength (µm)")
    ax.set_ylabel("Best achieved raw null depth")
    # ax.set_title("History of Deepest Nulls")
    # ax.grid(True, which="both", ls="--", lw=0.5)
    ax.legend() 
    ax.set_xlim(0, 18.5)
    ax.set_ylim(1e-7, 1e-1)
    plt.savefig(plot_dir + "nice1_null-history.pdf", bbox_inches='tight')
    # plt.show()

if __name__ == "__main__":
    generate_plots()




    # load null requirement data
    df = pd.read_csv("null-depth-requirement.csv")
    wl_req = df["Wavelength (m)"].values
    null_req = df["On-axis null depth requirement"].values

    # set up parameters
    wl = 4.7e-6  # wavelength, m
    beam_radius = 4e-3  # beam radius at fibre collimator entrance, m
    mean_null_req = np.interp(wl, wl_req, null_req)
    fibre_tp_req = 0.90  # unitless
    opd_drift_std = 0.59e-9  # m
    deltaI_drift_std = 0.08e-2  # unitless
    derive_fast_dynamic_error_budget(wl, beam_radius, mean_null_req)

    plot_null_history()
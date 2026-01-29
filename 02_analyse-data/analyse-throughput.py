from uncertainties import ufloat

# measured powers (relative)
tp_b1_controls = 1 / ufloat(1.110, 0.02)
# tp_b2_controls = 1 / ufloat(1.11, 0.02)
tp_b1_aps = 1 / ufloat(1.050, 0.02)
# tp_b2_aps = ufloat(0.78, 0.01) / tp_b2_controls
# tp_b1_mmz = ufloat(0.09, 0.01) / tp_b1_controls
# tp_b2_mmz = ufloat(0.10, 0.01) / tp_b2_controls
tp_b1_mmz = (ufloat(0.18, 0.02) + ufloat(0.19, 0.02) + ufloat(0.22, 0.02) + ufloat(0.22, 0.02)) / 4
tp_b1_mmz_constr_single_output = 2 * tp_b1_mmz  # constructive interference
# tp_b2_mmz = ufloat(0.18, 0.01) / tp_b2_controls
tp_b1_mmz_constr_both_outputs = 4 * tp_b1_mmz  # constructive interference
tp_b1_sf = ufloat(0.63, 0.02)

# total throughput
tp_total = tp_b1_controls * tp_b1_aps * tp_b1_mmz_constr_single_output * tp_b1_sf
qe_camera = ufloat(0.60, 0.05)  # estimated quantum efficiency of the camera

pce_total = tp_total * qe_camera # total photon conversion efficiency

# print a results as latex table:
# Location, beam 1, beam 2
print(f"Control section & {tp_b1_controls*100:.1uL} \\\\")
print(f"Achronatic phase-shifter & {tp_b1_aps*100:.1uL} \\\\")
print(f"MMZ (raw measurement) & {tp_b1_mmz*100:.1uL} \\\\")
print(f"MMZ (constructive, single output) & {tp_b1_mmz_constr_single_output*100:.1uL} \\\\")
print(f"MMZ (constructive, both outputs) & {tp_b1_mmz_constr_both_outputs*100:.1uL} \\\\")
print(f"SF & {tp_b1_sf*100:.1uL} \\\\")
print(f"Total throughput (excluding camera) & {tp_total*100:.1uL} \\\\")
print(f"Camera QE & {qe_camera*100:.1uL} \\\\")
print("\\midrule")
print(f"Total & {pce_total*100:.2uL} \\\\")


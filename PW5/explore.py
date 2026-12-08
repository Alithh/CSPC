import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

d = pd.read_csv("data/seismogram_A.csv")
t = d["time_s"].to_numpy()
Z = d["Z"].to_numpy()
N = d["N"].to_numpy()
E = d["E"].to_numpy()
fs = 1 / (t[1] - t[0])
print("fs =", fs, "Hz")

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Z, N, E], "ZNE"):
    a.plot(t, x * 1000, lw=0.5)          # m/s -> mm/s
    a.set_ylabel(f"{name} [mm/s]")
ax[-1].set_xlabel("time [s]")
fig.suptitle("Seismogram A")
plt.savefig("figures/step1_record.png", dpi=150)

ax[0].set_xlim(0, 60)
for a, x in zip(ax, [Z, N, E]):
    a.set_ylim(x[t < 60].min() * 1000, x[t < 60].max() * 1000)
plt.savefig("figures/step1_zoom60.png", dpi=150)
#plt.show()
Nn = len(Z)
X = np.fft.fft(Z)
f = np.fft.fftfreq(Nn, d=1/fs)
amp = np.abs(X) / Nn * 2

fig, ax = plt.subplots(2, 1, figsize=(10, 6))
ax[0].plot(np.arange(Nn), amp, lw=0.5)
ax[0].set_xlabel("index"); ax[0].set_ylabel("amplitude [m/s]")
ax[1].plot(f, amp, lw=0.5)
ax[1].set_xlabel("frequency [Hz]"); ax[1].set_ylabel("amplitude [m/s]")
fig.suptitle("Step 2a: FFT of Z")
plt.tight_layout()
plt.savefig("figures/step2a_fft.png", dpi=150)

def spectrum(x):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1/fs)
    m = f > 0                       # positive frequencies only
    return f[m], np.abs(X[m]) / len(x) * 2

plt.figure(figsize=(8, 5))
plt.loglog(*spectrum(Z), lw=0.5, label="whole record")
plt.loglog(*spectrum(Z[t < 60]), lw=0.5, label="quiet part (0–60 s)")
plt.xlabel("frequency [Hz]"); plt.ylabel("amplitude [m/s]")
plt.legend(); plt.title("Step 2b: noise vs earthquake")
plt.savefig("figures/step2b_loglog.png", dpi=150)
#plt.show()
Nn = len(Z)
X = np.fft.fft(Z)
f = np.fft.fftfreq(Nn, d=1/fs)
amp = np.abs(X) / Nn * 2

fig, ax = plt.subplots(2, 1, figsize=(10, 6))
ax[0].plot(np.arange(Nn), amp, lw=0.5)
ax[0].set_xlabel("index"); ax[0].set_ylabel("amplitude [m/s]")
ax[1].plot(f, amp, lw=0.5)
ax[1].set_xlabel("frequency [Hz]"); ax[1].set_ylabel("amplitude [m/s]")
fig.suptitle("Step 2a: FFT of Z")
plt.tight_layout()
plt.savefig("figures/step2a_fft.png", dpi=150)

def spectrum(x):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1/fs)
    m = f > 0                       # positive frequencies only
    return f[m], np.abs(X[m]) / len(x) * 2

plt.figure(figsize=(8, 5))
plt.loglog(*spectrum(Z), lw=0.5, label="whole record")
plt.loglog(*spectrum(Z[t < 60]), lw=0.5, label="quiet part (0–60 s)")
plt.xlabel("frequency [Hz]"); plt.ylabel("amplitude [m/s]")
plt.legend(); plt.title("Step 2b: noise vs earthquake")
plt.savefig("figures/step2b_loglog.png", dpi=150)
#plt.show()

print("ifft(fft(Z)) == Z ?", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))

def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0   # delete everything outside a..b Hz
    return np.fft.ifft(X).real

Zf = bandpass(Z, fs, 0.5, 10)
Nf = bandpass(N, fs, 0.5, 10)
Ef = bandpass(E, fs, 0.5, 10)

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Zf, Nf, Ef], "ZNE"):
    a.plot(t, x * 1000, lw=0.5)
    a.set_ylabel(f"{name} filtered [mm/s]")
ax[-1].set_xlabel("time [s]")
fig.suptitle("Step 3b: filtered 0.5–10 Hz")
plt.savefig("figures/step3b_filtered.png", dpi=150)

plt.figure(figsize=(10, 4))
plt.plot(t, (Z - Zf) * 1000, lw=0.5)
plt.xlabel("time [s]"); plt.ylabel("Z - filtered Z [mm/s]")
plt.title("Step 3c: what the filter removed")
plt.savefig("figures/step3c_removed.png", dpi=150)
#plt.show()
def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

w = int(0.5 * fs)                    # 0.5 s window = 50 samples
envZ = envelope(Zf, w)               # vertical (for the P-wave)
H = np.sqrt(Nf**2 + Ef**2)           # total horizontal motion
envH = envelope(H, w)                # horizontal (for the S-wave)

plt.figure(figsize=(10, 5))
for sec in (0.05, 0.5, 5):
    plt.plot(t, envelope(Zf, int(sec * fs)) * 1000, lw=0.8, label=f"window {sec} s")
plt.xlabel("time [s]"); plt.ylabel("envelope of Z [mm/s]")
plt.legend(); plt.title("Step 4: envelope of filtered Z, three windows")
plt.savefig("figures/step4_envelopes.png", dpi=150)

plt.xlim(95, 130)
plt.savefig("figures/step4_envelopes_zoom.png", dpi=150)
#plt.show()
from scipy.signal import find_peaks

iP = np.argmax(envZ > 0.05 * envZ.max())
tP = t[iP]

after = t > tP + 2
iS = np.argmax(envH[after] > 0.10 * envH.max())
tS = t[after][iS]

peaks, _ = find_peaks(envH)
t_max = t[peaks[np.argmax(envH[peaks])]]

print(f"tP = {tP:.2f} s")
print(f"tS = {tS:.2f} s")
print(f"max of horizontal envelope at {t_max:.2f} s ({t_max - tS:.1f} s after tS)")

fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 7))
for a, x, name in zip(ax, [Z, N, E], "ZNE"):
    a.plot(t, x * 1000, lw=0.5)
    a.axvline(tP, color="red", ls="--", label="tP")
    a.axvline(tS, color="green", ls="--", label="tS")
    a.axvline(t_max, color="gray", ls=":", label="max")
    a.set_ylabel(f"{name} [mm/s]")
ax[0].legend(loc="upper right")
ax[-1].set_xlabel("time [s]")
fig.suptitle("Step 5: P and S arrivals")
plt.savefig("figures/step5_arrivals.png", dpi=150)
#plt.show()
vP, vS = 6.2, 3.6                       # km/s
k = 1/vS - 1/vP                         # s/km

R = (tS - tP) / k                       # distance in km
dR = 1 / k                              # change in R if tS changes by 1 s
t0 = tP - R / vP                        # origin time

print(f"tS - tP = {tS - tP:.2f} s")
print(f"R = {R:.1f} km")
print(f"1 s error in tS -> R changes by {dR:.1f} km "
      f"(R between {R - dR:.0f} and {R + dR:.0f} km)")
print(f"origin time t0 = {t0:.2f} s")
from scipy.signal import spectrogram

fq, ts, S = spectrogram(Z, fs=fs, nperseg=256)      # RAW Z, not filtered

plt.figure(figsize=(10, 5))
plt.pcolormesh(ts, fq, 10 * np.log10(S + 1e-30), shading="auto")
plt.colorbar(label="power [dB]")
plt.axvline(tP, color="red", ls="--", label="tP")
plt.axvline(tS, color="white", ls="--", label="tS")
plt.ylim(0, 10)
plt.xlabel("time [s]"); plt.ylabel("frequency [Hz]")
plt.legend(loc="upper right")
plt.title("Step 7: spectrogram of raw Z")
plt.savefig("figures/step7_spectrogram.png", dpi=150)
#plt.show()
PGV = np.sqrt(N**2 + E**2).max() * 100

M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

print(f"PGV = {PGV:.3f} cm/s")
print(f"M = {M:.2f}")

print(f"ignoring log10 R at 2x distance: M would drop by {np.log10(2) / 0.55:.2f}")

print(f"one magnitude larger -> PGV x {10**0.55:.2f} = {PGV * 10**0.55:.2f} cm/s")
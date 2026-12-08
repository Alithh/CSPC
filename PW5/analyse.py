import os
import numpy as np
import pandas as pd

# ---------- settings (same for both earthquakes) ----------
VP, VS = 6.2, 3.6          # km/s
A, B = 0.5, 8.0           # band-pass cut-offs in Hz
WINDOW = 0.5               # envelope window in s


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1/fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, w):
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def analyse(csv_file):
    # read
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    Z, N, E = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
    fs = 1 / (t[1] - t[0])

    # step 3: filter
    Zf, Nf, Ef = (bandpass(x, fs, A, B) for x in (Z, N, E))

    # step 4: envelopes
    w = int(WINDOW * fs)
    envZ = envelope(Zf, w)
    envH = envelope(np.sqrt(Nf**2 + Ef**2), w)

    # step 5: arrival times
    tP = t[np.argmax(envZ > 0.05 * envZ.max())]
    after = t > tP + 2
    tS = t[after][np.argmax(envH[after] > 0.10 * envH.max())]

    # step 6: distance and origin time
    R = (tS - tP) / (1/VS - 1/VP)
    t0 = tP - R / VP

    # step 8: magnitude
    PGV = np.sqrt(N**2 + E**2).max() * 100      # raw, cm/s
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return {
        "record": os.path.basename(csv_file),
        "tP_s": round(tP, 2),
        "tS_s": round(tS, 2),
        "R_km": round(R, 1),
        "t0_s": round(t0, 2),
        "PGV_cms": round(PGV, 3),
        "M": round(M, 2),
    }


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rows = [analyse("data/seismogram_A.csv"),
            analyse("data/seismogram_B.csv")]
    table = pd.DataFrame(rows)
    table.to_csv("results/events.csv", index=False)
    print(table)
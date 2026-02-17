import numpy as np
import scipy
from signal_processing_functions import min_max_normalize


# data shape: (6, size)  i.e. 6 signals (axes) x time samples
# axis order:
#     0: thigh_x
#     1: thigh_y
#     2: thigh_z
#     3: wrist_x
#     4: wrist_y
#     5: wrist_z

# Add features in sections below. You don't need to add all features if you feel that they are not needed.
# Your XGBoost model will run with just the one example feature, but you job is to add features to make the performance better.
# You can test your features by running the XGBoost with different feature sets, and choose the best ones. 
# TODOs are examples of what kind of features you could add.
# Give short reasoning to why you have chosen the features that you decide to use

# Notes:
# - Keep features as 1D outputs per window.
# - The code normalizes each feature vector per window for simplicity.

def get_activity_features(data: np.ndarray, size: int, fs: float) -> np.ndarray:
    """Feature extraction scaffold inspired by Logacjov et al., HARTH (2021)."""
    features = []

    # Gravity vs movement split
   
    gravity = np.zeros((len(data), size))
    movement = np.zeros((len(data), size))

    # Butterworth 
    sos = scipy.signal.butter(4, 1.0, btype="lowpass", fs=fs, output="sos")

    for i in range(len(gravity)):
        gravity[i, :] = scipy.signal.sosfiltfilt(sos, data[i, :])
        movement[i, :] = data[i, :] - gravity[i, :]

    # Derived signals (optional to use in your features)
    thigh_mag = np.linalg.norm(data[0:3, :], axis=0)
    wrist_mag = np.linalg.norm(data[3:6, :], axis=0)
    move_thigh_mag = np.linalg.norm(movement[0:3, :], axis=0)
    move_wrist_mag = np.linalg.norm(movement[3:6, :], axis=0)

    
    # TODO ADD statistical features from gravity component
    features.append(np.mean(gravity, axis=1))
    features.append(np.std(gravity, axis=1))
    features.append(np.min(gravity, axis=1))
    features.append(np.max(gravity, axis=1))

    # TODO ADD features from movement component
    features.append(np.mean(move_thigh_mag))
    features.append(np.std(move_thigh_mag))
    features.append(np.mean(move_wrist_mag))
    features.append(np.std(move_wrist_mag))

    # TODO ADD frequency-domain features 
    # Use rfftfreq(..., d=1/fs) so frequencies are in Hz
    for i in range(len(movement)):
        fft_vals = np.abs(np.fft.rfft(movement[i, :]))
        fft_freq = np.fft.rfftfreq(len(movement[i, :]), d=1/fs)
        # Peak frequency
        peak_freq = fft_freq[np.argmax(fft_vals)]
        features.append(peak_freq)
    
    # TODO ADD shape/event features (zero crossings, turning points, peaks)
    for i in range(len(movement)):
        # Zero crossings
        zero_crossings = np.sum(np.diff(np.sign(movement[i, :])) != 0)
        features.append(zero_crossings)
        # Peaks
        peaks, _ = scipy.signal.find_peaks(movement[i, :])
        features.append(len(peaks))
        # Turning points (peaks + troughs)
        troughs, _ = scipy.signal.find_peaks(-movement[i, :])
        features.append(len(troughs))
  
    # TODO ADD Polynomial features
    for i in range(len(movement)):
        coeffs = np.polyfit(np.arange(len(movement[i, :])), movement[i, :], deg=3)
        features.extend(coeffs)  # add 4 coefficients per axis

    # TODO ADD Correlation features
    # ADD Here
    corr = axes_corr(data)
    features.append(corr)

    #TODO Reasons for chosen features
    # mean, std, min, max
    # peak frequency
    # shape/event features
    # polynomial features
    # correlation features

    # Normalization
    for i, feat in enumerate(features):
        features[i] = min_max_normalize(feat)

    features = np.ravel(features)
    features = np.nan_to_num(features)

    return np.ravel(features)


# If you extract correlation features
def axes_corr(data):
    """
    Compute correlation between all 6 axes and between thigh/wrist magnitudes.
    Assumes data shape is (6, size):
      [thigh_x, thigh_y, thigh_z, wrist_x, wrist_y, wrist_z]
    """
    eps = 1e-8
    corr = []

    # axis-axis correlations
    for i in range(6):
        for j in range(i + 1, 6):
            x = data[i, :]
            y = data[j, :]
            denom = (np.std(x) * np.std(y)) + eps
            corr.append((np.mean(x * y) - np.mean(x) * np.mean(y)) / denom)

    # magnitude correlation (thigh vs wrist)
    thigh_mag = np.linalg.norm(data[0:3, :], axis=0)
    wrist_mag = np.linalg.norm(data[3:6, :], axis=0)
    denom = (np.std(thigh_mag) * np.std(wrist_mag)) + eps
    corr.append((np.mean(thigh_mag * wrist_mag) - np.mean(thigh_mag) * np.mean(wrist_mag)) / denom)

    return np.array(corr)

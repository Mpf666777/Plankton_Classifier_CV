"""
feature_extractor.py - feature extraction for the plankton classifier.

Each image gets:
  60 hand-made numbers : size 7 | shape 23 | intensity 18 | glcm 12
  2048 deep numbers    : frozen ImageNet ResNet-50 (last layer removed)
Both are computed for 3 views (original, vertical flip, horizontal flip) for test-time augmentation.

Used by run_model.py (extract_features) and train_model.py.
Run directly to extract the training set:  python feature_extractor.py  ->  features_train.npz

Note: on macOS torch and OpenCV / scikit-learn ship different OpenMP libraries, so torch has to be
imported first, and this file has to be imported before sklearn / joblib.load.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # let the two OpenMP copies coexist

# torch first (see note above)
import torch
import torchvision

import sys
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import graycomatrix, graycoprops
from skimage.filters import threshold_otsu, apply_hysteresis_threshold
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_FILE = os.path.join(HERE, "resnet50_weights.npz")
MODEL_FILE = os.path.join(HERE, "trained_model.pkl")

GROUPS = ["size", "shape", "intensity", "glcm"]
HAND_SIZES = [7, 23, 18, 12]      # 60 hand-made numbers
DEEP_DIMS = 2048                  # ResNet-50 output
C_DEEP = 224                      # ResNet input size
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


# ------------------------------------------------------------------------1. segmentation

def phase_congruency(img, n_scales=4, n_orient=6, min_wavelength=3, mult=2.1,
                     sigma_onf=0.55, k=2.0, cutoff=0.5, g=10, eps=1e-4):
    """Kovesi phase congruency (0-1). High where all scales are in phase = an edge,
    whatever the contrast, so faint spines and chains are found too."""
    im = img.astype(np.float64)
    rows, cols = im.shape
    F = np.fft.fft2(im)

    # Frequency grid: radius and angle of every frequency
    fy, fx = np.meshgrid(np.fft.fftfreq(rows), np.fft.fftfreq(cols), indexing="ij")
    radius = np.hypot(fx, fy)
    radius[0, 0] = 1                                  # avoid log(0) at the centre
    theta = np.arctan2(-fy, fx)
    lowpass = 1 / (1 + (radius / 0.45) ** 30)

    # One log-Gabor band-pass filter per scale
    radial = []
    for s in range(n_scales):
        f0 = 1 / (min_wavelength * mult ** s)         # centre frequency of this scale
        log_gabor = np.exp(-np.log(radius / f0) ** 2 / (2 * np.log(sigma_onf) ** 2))
        log_gabor = log_gabor * lowpass
        log_gabor[0, 0] = 0                           # no DC component
        radial.append(log_gabor)

    energy_total = np.zeros_like(im)
    amplitude_total = np.zeros_like(im)

    for o in range(n_orient):
        # Angular filter for this orientation
        angle = o * np.pi / n_orient
        d_theta = np.abs(np.arctan2(np.sin(theta - angle), np.cos(theta - angle)))
        spread = (np.cos(np.minimum(d_theta * n_orient / 2, np.pi)) + 1) / 2

        # Complex response at each scale: real = even (line), imag = odd (step edge)
        responses = [np.fft.ifft2(F * radial[s] * spread) for s in range(n_scales)]
        amplitudes = [np.abs(r) for r in responses]

        sum_even = sum(r.real for r in responses)
        sum_odd = sum(r.imag for r in responses)
        sum_amp = sum(amplitudes)

        # Mean phase direction
        norm = np.hypot(sum_even, sum_odd) + eps
        mean_even = sum_even / norm
        mean_odd = sum_odd / norm

        # Energy: how well each scale agrees with the mean phase
        energy = 0
        for r in responses:
            agree = r.real * mean_even + r.imag * mean_odd
            disagree = np.abs(r.real * mean_odd - r.imag * mean_even)
            energy = energy + agree - disagree

        # Remove the expected noise energy (estimated from the finest scale)
        tau = np.median(amplitudes[0]) / np.sqrt(np.log(4))
        total_tau = tau * (1 - (1 / mult) ** n_scales) / (1 - 1 / mult)
        noise = total_tau * np.sqrt(np.pi / 2) + k * total_tau * np.sqrt((4 - np.pi) / 2)
        energy = np.maximum(energy - noise, 0)

        # Down-weight points where only one scale responds (narrow frequency spread)
        width = (sum_amp / (np.maximum.reduce(amplitudes) + eps) - 1) / (n_scales - 1)
        weight = 1 / (1 + np.exp(g * (cutoff - width)))

        energy_total += energy * weight
        amplitude_total += sum_amp

    return energy_total / (amplitude_total + eps)


def segment(img):
    """Find the organism (dark on light). Returns: mask, largest region (or None), n of regions."""
    inv = 255 - img                                   # organism becomes bright
    if inv.max() == inv.min():                        # blank image
        return np.zeros(img.shape, bool), None, 0

    # Otsu gets the dark body, phase congruency the faint thin parts
    otsu = inv > threshold_otsu(inv)
    pc = phase_congruency(img)
    edges = apply_hysteresis_threshold(pc, 0.1, 0.3)

    # Join both, close small gaps, fill the inside
    mask = otsu | edges
    mask = ndi.binary_closing(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)

    regions = regionprops(label(mask), intensity_image=inv)
    if not regions:
        return mask, None, 0

    largest = max(regions, key=lambda r: r.area)
    return mask, largest, len(regions)


def crop(img, mask):
    """Bounding box of everything in the mask, +2 px margin."""
    if not mask.any():
        return img

    rows, cols = np.nonzero(mask)
    top = max(rows.min() - 2, 0)
    left = max(cols.min() - 2, 0)
    bottom = rows.max() + 3
    right = cols.max() + 3
    return img[top:bottom, left:right]


def square_canvas(img, size):
    """Pad to a white square (keeps aspect ratio), then resize to size x size."""
    h, w = img.shape
    s = max(h, w)
    canvas = np.full((s, s), 255, np.uint8)

    # Paste the image in the centre
    y0 = (s - h) // 2
    x0 = (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img

    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


# ------------------------------------------------------------------------2. hand-made features

def f_size(img, cropped):
    """7 numbers: image size and organism box size (images aren't rescaled, so size matters)."""
    h, w = img.shape
    ch, cw = cropped.shape
    return [np.log(h), np.log(w), np.log(h * w), w / h,
            np.log(cw), np.log(ch), ch / cw]


def f_shape(obj, n_objects, img_area):
    """23 numbers about the shape of the largest object."""
    if obj is None:
        return [0] * 23

    area = obj.area
    perim = obj.perimeter
    major = obj.axis_major_length
    minor = obj.axis_minor_length

    # Skeleton: tips = spines / chain ends, junctions = branches
    skel = skeletonize(obj.image)
    neighbours = ndi.convolve(skel.astype(int), np.ones((3, 3), int), mode="constant") - skel
    skel_len = skel.sum()
    tips = (skel & (neighbours == 1)).sum()
    junctions = (skel & (neighbours >= 3)).sum()

    # Hu moments are tiny and span many orders of magnitude -> log scale
    hu = obj.moments_hu
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)

    elongation = minor / (major + 1e-6)               # 1 = round
    complexity = perim / (np.sqrt(area) + 1e-6)       # wiggly outline -> high
    fill = area / img_area                            # how much of the image it covers
    skel_ratio = skel_len / (np.sqrt(area) + 1e-6)

    return [np.log(area + 1), np.log1p(perim), np.log1p(major), np.log1p(minor),
            elongation, complexity,
            obj.eccentricity, obj.solidity, obj.extent, fill,
            obj.euler_number,                         # 1 - number of holes
            n_objects,                                # chains often break into pieces
            np.log1p(skel_len), tips, junctions, skel_ratio,
            *hu]


def f_intensity(obj):
    """18 numbers: mean, std and 16-bin histogram of darkness inside the object."""
    if obj is None:
        return [0] * 18

    values = obj.image_intensity[obj.image]           # only pixels inside the object
    hist = np.histogram(values, bins=16, range=(0, 256))[0]
    hist = hist / (hist.sum() + 1e-7)
    return [values.mean(), values.std(), *hist]


def f_glcm(cropped):
    """12 numbers: GLCM texture, 4 stats x 3 distances, averaged over 4 directions."""
    small = square_canvas(cropped, 64)
    q = small // 32                                   # 8 grey levels

    angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
    m = graycomatrix(q, distances=[1, 2, 4], angles=angles,
                     levels=8, symmetric=True, normed=True)

    out = []
    for prop in ["contrast", "correlation", "energy", "homogeneity"]:
        per_distance = graycoprops(m, prop).mean(axis=1)   # average over directions
        out.extend(per_distance)
    return out


# ------------------------------------------------------------------------3. hand features per image

def extract(path):
    """One image -> 60 hand features + 224x224 canvas for ResNet."""
    cv2.setNumThreads(1)                              # joblib already runs in parallel
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not read image: {path}")

    mask, obj, n_objects = segment(img)
    cropped = crop(img, mask)

    hand = (f_size(img, cropped)
            + f_shape(obj, n_objects, img.size)
            + f_intensity(obj)
            + f_glcm(cropped))

    canvas = square_canvas(cropped, C_DEEP)
    return np.array(hand, np.float32), canvas


def hand_features(paths):
    """All images in parallel -> hand (N, 3, 60) and canvases (N, 224, 224).
    Hand features don't change with flips, so the 3 views are just copies."""
    out = Parallel(n_jobs=-1)(delayed(extract)(p) for p in paths)

    hand = np.stack([o[0] for o in out])              # (N, 60)
    canvases = np.stack([o[1] for o in out])          # (N, 224, 224)

    hand = np.repeat(hand[:, None, :], 3, axis=1)     # (N, 3, 60)
    return hand, canvases


# ------------------------------------------------------------------------ 4. deep features (ResNet-50)

def load_resnet(weights=None):
    """Frozen ImageNet ResNet-50 without its 1000-class layer -> outputs 2048 numbers.
    Weights from resnet50_weights.npz; downloaded once if the file doesn't exist."""
    net = torchvision.models.resnet50(weights=None)
    net.fc = torch.nn.Identity()                      # drop the classifier layer

    if weights is None and os.path.exists(WEIGHTS_FILE):
        w = np.load(WEIGHTS_FILE)
        weights = {k: w[k] for k in w.files}

    if weights is None:
        print("downloading ImageNet ResNet-50 weights...")
        pre = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        weights = {k: v.numpy() for k, v in pre.state_dict().items() if not k.startswith("fc.")}
        np.savez(WEIGHTS_FILE, **weights)

    state = {k: torch.from_numpy(np.asarray(v)) for k, v in weights.items()}
    net.load_state_dict(state)
    return net.eval()                                 # eval mode: no training


def deep_features(canvases, weights=None, batch=64):
    """Canvases (N, 224, 224) -> ResNet features (N, 3, 2048) for the 3 views."""
    net = load_resnet(weights)

    # ImageNet normalisation
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    original = canvases
    v_flip = canvases[:, ::-1, :]
    h_flip = canvases[:, :, ::-1]

    views = []
    with torch.no_grad():                             # no gradients needed
        for view in [original, v_flip, h_flip]:
            out = []
            for i in range(0, len(view), batch):
                x = np.ascontiguousarray(view[i:i + batch])
                x = torch.from_numpy(x).float() / 255
                x = x.unsqueeze(1).repeat(1, 3, 1, 1)     # grey -> 3 channels
                x = (x - mean) / std
                out.append(net(x).numpy())
            views.append(np.vstack(out))              # (N, 2048)

    return np.stack(views, axis=1).astype(np.float32)     # (N, 3, 2048)


# ------------------------------------------------------------------------ 5. entry point for run_model.py

def extract_features(image_paths):
    """List of image paths -> one row per image (N, 6324) = 3 views x (60 hand + 2048 deep)."""
    # OpenCV can't read Path objects
    paths = [str(p) for p in image_paths]

    hand, canvases = hand_features(paths)             # (N, 3, 60)
    deep = deep_features(canvases)                    # (N, 3, 2048)

    # Hand and deep side by side for each view
    combined = np.concatenate([hand, deep], axis=2)   # (N, 3, 2108)

    # Flatten the 3 views into one row
    n_images = combined.shape[0]
    return combined.reshape(n_images, -1)             # (N, 6324)


def list_images(folder):
    """Images under folder; label = sub-folder name (None if the image is directly in folder)."""
    paths, labels = [], []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if not f.lower().endswith(IMAGE_TYPES):
                continue
            paths.append(os.path.join(root, f))
            in_subfolder = os.path.abspath(root) != os.path.abspath(folder)
            labels.append(os.path.basename(root) if in_subfolder else None)
    return paths, labels


# ------------------------------------------------------------------------ 6. classifier helpers
# scale_columns and predict_tta must stay in this file: trained_model.pkl refers to them

def scale_columns(X, weights):
    return X * weights


def make_classifier(sizes, pca_dims=300, C=3, seed=0):
    """Scaler -> group weights -> PCA -> RBF SVM."""
    from sklearn.preprocessing import StandardScaler, FunctionTransformer
    from sklearn.decomposition import PCA
    from sklearn.svm import SVC
    from sklearn.pipeline import make_pipeline

    # Each group weighted 1/sqrt(size) so big groups don't dominate the SVM distance
    weights = np.concatenate([np.full(n, 1 / np.sqrt(n)) for n in sizes]).astype(np.float32)

    # Deep group gets more say: x sqrt(6) -> 6x influence (SVM uses squared distances)
    if sizes[-1] == DEEP_DIMS:
        weights[-DEEP_DIMS:] *= np.sqrt(6)

    return make_pipeline(StandardScaler(),
                         FunctionTransformer(scale_columns, kw_args={"weights": weights}),
                         PCA(min(pca_dims, sum(sizes)), random_state=seed),
                         SVC(C=C, gamma="scale"))


def predict_tta(model, views):
    """Test-time augmentation: a flipped plankton is still the same class, so we score the
    original + 2 flips and add up the SVM class scores (not votes, so a confident view counts
    more). Random mistakes on one view get outvoted by the other two."""
    scores = 0
    for v in range(views.shape[1]):
        scores = scores + model.decision_function(views[:, v])
    best = scores.argmax(axis=1)
    return model.classes_[best]


# ------------------------------------------------------------------------ 7. training-set extraction

def _extract_training_set(data_dir="train", out="features_train.npz"):
    """Features for every training image (once, ~10-20 min) -> features_train.npz."""
    import time
    t0 = time.time()

    paths, names = list_images(data_dir)
    classes = sorted(set(names))                      # alphabetical = label_mapping.json order
    labels = np.array([classes.index(n) for n in names])
    print(f"{len(paths)} images, {len(classes)} classes")

    hand, canvases = hand_features(paths)
    print(f"hand features {hand.shape} ({time.time() - t0:.0f}s)")

    deep = deep_features(canvases)                    # downloads the weights the first time
    print(f"deep features {deep.shape} ({time.time() - t0:.0f}s)")

    np.savez_compressed(out, H=hand, D=deep, labels=labels, classes=np.array(classes))
    print(f"saved {out}")


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "train"
    _extract_training_set(folder)

"""Plotting helpers for the WCS chart (rows A-J x columns 0-40)."""
import numpy as np
import matplotlib.pyplot as plt

ROWS = list("ABCDEFGHIJ")


def lab_to_rgb(lab):
    """CIELAB -> sRGB in [0, 1] (D65 white; adequate for display only)."""
    lab = np.atleast_2d(np.asarray(lab, float))
    L, a, b = lab[:, 0], lab[:, 1], lab[:, 2]
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    f = np.stack([fx, fy, fz], 1)
    xyz = np.where(f ** 3 > 0.008856, f ** 3, (f - 16 / 116) / 7.787)
    xyz *= np.array([0.95047, 1.0, 1.08883])
    M = np.array([[3.2406, -1.5372, -0.4986],
                  [-0.9689, 1.8758, 0.0415],
                  [0.0557, -0.2040, 1.0570]])
    rgb = xyz @ M.T
    rgb = np.where(rgb > 0.0031308, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - 0.055, 12.92 * rgb)
    return np.clip(rgb, 0, 1)


def chart_image(values, chips, fill=np.nan):
    """values: dict or Series cnum -> scalar or RGB triple. Returns (10, 41[, 3])."""
    first = next(iter(values.values())) if isinstance(values, dict) else values.iloc[0]
    depth = np.size(first)
    img = np.full((10, 41, depth) if depth > 1 else (10, 41), fill, float)
    info = chips.set_index("cnum")
    for c, v in (values.items() if isinstance(values, dict) else values.items()):
        r, col = ROWS.index(info.at[c, "row"]), int(info.at[c, "col"])
        img[r, col] = v
    return img


def plot_chart(values, chips, ax=None, title=None, cmap="viridis", foci=None,
               vmin=None, vmax=None, colorbar=False):
    """Draw values on the WCS chart. RGB triples are shown as colours,
    scalars with `cmap`. `foci` = iterable of cnum to circle."""
    ax = ax or plt.gca()
    img = chart_image(values, chips)
    if img.ndim == 3:
        img = np.where(np.isnan(img), 1.0, img)
        ax.imshow(img, aspect="auto", interpolation="none")
    else:
        im = ax.imshow(np.ma.masked_invalid(img), aspect="auto", interpolation="none",
                       cmap=cmap, vmin=vmin, vmax=vmax)
        if colorbar:
            plt.colorbar(im, ax=ax, fraction=0.025)
    if foci is not None:
        info = chips.set_index("cnum")
        for c in foci:
            ax.plot(int(info.at[c, "col"]), ROWS.index(info.at[c, "row"]), "o",
                    mfc="none", mec="k", ms=7, mew=1.5)
    ax.set_yticks(range(10), ROWS)
    ax.set_xticks([0, 10, 20, 30, 40])
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def naming_colours(cnum, labels, lab):
    """Colour each chip by the mean CIELAB colour of its word's chips."""
    labels = np.asarray(labels)
    out = {}
    for w in np.unique(labels):
        m = labels == w
        rgb = lab_to_rgb(lab.loc[np.asarray(cnum)[m]].to_numpy().mean(0))[0]
        for c in np.asarray(cnum)[m]:
            out[c] = rgb
    return out

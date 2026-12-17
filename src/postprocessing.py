"""Post-processing: clean the raw mask in 4 steps. Pure geometry, no training.

1. Threshold p >= 0.5 and split into 3D connected components (26 neighbours).
2. Main block = the component of at least v_min mm^3 with the largest probability mass sum(p).
3. Keep another component only if it passes ALL of:
     volume >= v_sec and >= alpha * volume(main) ; max p >= peak ; surface distance to main <= r_max ;
     for bilateral scans, on the same side of the midline as the main block.
4. Fill holes in 3D.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

LOCKED = {"threshold": 0.5, "v_min": 150, "v_sec": 150, "alpha": 0.05, "peak": 0.7, "r_max": 40}


def _surface_points(component_crop, origin_zyx, spacing):
    """6-connected boundary voxels of a (cropped) component, in physical millimetres."""
    surface = component_crop ^ ndi.binary_erosion(component_crop, ndi.generate_binary_structure(3, 1))
    coords = np.argwhere(surface) + np.asarray(origin_zyx, dtype=int)
    return coords.astype(np.float64) * spacing


def postprocess(probability, config=None, spacing_zyx=(1, 1, 1), bilateral=False):
    """Return the post-processed boolean mask for a (D, H, W) probability volume."""
    cfg = {**LOCKED, **(config or {})}
    prob = np.asarray(probability)
    spacing = np.asarray(spacing_zyx, dtype=float)
    if prob.ndim != 3 or not np.isfinite(prob).all() or np.any((prob < 0) | (prob > 1)):
        raise ValueError("Expected finite 3D probabilities between 0 and 1")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Spacing must contain three positive finite values")

    # Step 1: threshold and label connected components (26 neighbours).
    structure = np.ones((3, 3, 3), dtype=bool)
    mask = prob >= cfg["threshold"]
    if not mask.any():
        return mask
    labels, count = ndi.label(mask, structure)
    indices = np.arange(1, count + 1)
    volumes = np.bincount(labels.ravel(), minlength=count + 1)[1:] * np.prod(spacing)   # mm^3
    mass = np.bincount(labels.ravel(), weights=prob.ravel(), minlength=count + 1)[1:]    # sum of p

    # Step 2: main block. If no component reaches v_min, fall back to all components.
    valid = indices[volumes >= cfg["v_min"]]
    if not len(valid):
        valid = indices
    main = int(valid[np.argmax(mass[valid - 1])])
    selected = labels == main

    # Step 3: keep secondary components that satisfy every condition.
    bounds = ndi.find_objects(labels)
    main_box = bounds[main - 1]
    main_crop = labels[main_box] == main
    main_origin = [s.start for s in main_box]
    main_x = float(np.mean(np.where(main_crop)[2]) + main_origin[2])
    midline = (prob.shape[2] - 1) / 2
    alpha_volume = cfg["alpha"] * volumes[main - 1]
    main_tree = None
    for component in indices:
        if component == main:
            continue
        i = component - 1
        if volumes[i] < cfg["v_sec"] or volumes[i] < alpha_volume:
            continue
        box = bounds[i]
        x_slice = box[2]
        same_side = (not bilateral or
                     (x_slice.stop - 1 <= midline if main_x <= midline else x_slice.start >= midline))
        if not same_side:
            continue
        crop = labels[box] == component
        if float(prob[box][crop].max()) < cfg["peak"]:
            continue
        if main_tree is None:
            main_tree = cKDTree(_surface_points(main_crop, main_origin, spacing))
        points = _surface_points(crop, [s.start for s in box], spacing)
        if float(main_tree.query(points, k=1)[0].min()) <= cfg["r_max"]:
            selected[box] |= crop

    # Step 4: fill holes inside the selected region.
    return ndi.binary_fill_holes(selected)

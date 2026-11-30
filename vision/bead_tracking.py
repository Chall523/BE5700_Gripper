"""BE5700 V4.1: stable automatic acquisition and locked segmentation.
Manual vision testing only. No servo commands are sent.
"""
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import deque

CAMERA_ID = 1
MIN_AREA = 200
BASELINE_FRAMES = 15
LIVE_FRAMES = 5
ACQUISITION_WINDOW = 25
MAX_ACQUISITION_MISSES = 5


class BaselineBuffer:
    """Collect 15 good samples within 25 frames using one method."""
    def __init__(self):
        self.samples = deque(maxlen=ACQUISITION_WINDOW)

    def clear(self):
        self.samples.clear()

    def append(self, values):
        self.samples.append(values)

    def __len__(self):
        return sum(v is not None for v in self.samples)

    def baseline(self):
        valid = [v for v in self.samples if v is not None][-BASELINE_FRAMES:]
        if len(valid) < BASELINE_FRAMES:
            return None
        data = np.asarray(valid, dtype=float)
        median = np.median(data, axis=0)
        # Robust spread plus an outlier limit; reject unstable baselines.
        spread = np.percentile(data, 90, axis=0) - np.percentile(data, 10, axis=0)
        if np.any(spread[:2] / median[:2] > 0.04):
            return None
        if np.any(np.ptp(data[:, :2], axis=0) / median[:2] > 0.08):
            return None
        # Do not accept an object that moved substantially while baselining.
        if np.max(np.linalg.norm(data[:, 3:5] - median[3:5], axis=1)) > max(3, 0.05*min(median[:2])):
            return None
        return median[:3]


def disk(radius):
    size = 2 * max(0, int(radius)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def contours_of(mask):
    return cv2.findContours(mask, cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE)[0]


def hue_distance(h, center):
    # OpenCV hue wraps around at 180 (important for red beads).
    return np.abs((h.astype(np.float32) - center + 90) % 180 - 90)


def measure(mask):
    """Median of central silhouette chords, not the bounding rectangle."""
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, radius, _, (cx, cy) = cv2.minMaxLoc(dist)
    # The thickest interior region is less influenced by thin reflections.
    half_band = max(1, round(0.30 * radius))
    rows = range(max(0, cy-half_band), min(mask.shape[0], cy+half_band+1))
    cols = range(max(0, cx-half_band), min(mask.shape[1], cx+half_band+1))
    widths, heights = [], []
    for y in rows:
        xs = np.flatnonzero(mask[y])
        if xs.size:
            widths.append(xs[-1] - xs[0] + 1)
    for x in cols:
        ys = np.flatnonzero(mask[:, x])
        if ys.size:
            heights.append(ys[-1] - ys[0] + 1)
    if not widths or not heights:
        return None
    return float(np.median(widths)), float(np.median(heights)), (cx, cy)


def detect_bead(roi, min_sat=80, min_val=75, cleanup=2,
                weak_sat=15, hue_tol=14, adaptive=1, pale_seed=35, repair=1, previous_center=None, seed_threshold=None):
    """Return candidate, display mask and a conservative quality message."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    height, width = h.shape

    # 1. Try normal color detection, then a lower-saturation fallback.
    # Reject dark tape in both passes. Prefer compact objects over strips.
    yy, xx = np.ogrid[:height, :width]
    candidates = []
    for threshold in ([seed_threshold] if seed_threshold is not None else
                      dict.fromkeys([min_sat, min(min_sat, pale_seed)])):
        strong = ((s >= threshold) & (v >= min_val)).astype(np.uint8) * 255
        strong = cv2.morphologyEx(strong, cv2.MORPH_OPEN, disk(1))
        strong = cv2.morphologyEx(strong, cv2.MORPH_CLOSE, disk(1))
        candidates = []
        for c in contours_of(strong):
            area = cv2.contourArea(c)
            if area < MIN_AREA:
                continue
            x, y, w, bh = cv2.boundingRect(c)
            if x <= 1 or y <= 1 or x+w >= width-1 or y+bh >= height-1:
                continue
            if area / max(w*bh, 1) < 0.35 or min(w,bh)/max(w,bh) < 0.35:
                continue
            local = np.zeros_like(strong)
            cv2.drawContours(local, [c], -1, 255, cv2.FILLED)
            dist = cv2.distanceTransform(local, cv2.DIST_L2, 5)
            _, radius, _, center = cv2.minMaxLoc(dist)
            if radius < 5:
                continue
            score = radius**2
            if previous_center is not None:
                delta = np.linalg.norm(np.array(center)-previous_center)
                if delta > max(30, 3*radius):
                    continue
                score /= 1 + (delta / max(15, 2*radius))**2
            candidates.append((score, c, local, radius, center))
        if candidates:
            break
    if not candidates:
        return None, strong, "No compact colored seed"
    _, seed, seed_mask, radius, (cx, cy) = max(candidates, key=lambda item: item[0])
    core = ((xx-cx)**2 + (yy-cy)**2 <= (0.65*radius)**2) & (strong > 0) & (seed_mask > 0)
    if np.count_nonzero(core) < 12:
        return None, strong, "Insufficient colored core"
    pale_mode = threshold < min_sat

    # 2. Learn hue from the core, weighted by saturation. Circular mean
    # avoids the discontinuity between red at H=0 and red at H=179.
    angles = h[core].astype(float) * (2*np.pi/180)
    weights = s[core].astype(float)
    hue_vector = np.average(np.exp(1j*angles), weights=weights)
    hue_center = (np.angle(hue_vector) * 180/(2*np.pi)) % 180
    hue_spread = np.percentile(hue_distance(h[core], hue_center), 80)
    tolerance = min(32, max(hue_tol, float(hue_spread)+5))
    # Keep a brightness floor to suppress the dark green grip tape and
    # darker reflections. Adapt gently to the selected bead's core.
    local_val = max(min_val, int(0.65*np.median(v[core])))
    sx, sy, sw, sh = cv2.boundingRect(seed)
    pad = int(0.9*max(sw, sh))
    near = ((xx >= sx-pad) & (xx < sx+sw+pad) &
            (yy >= sy-pad) & (yy < sy+sh+pad) &
            ((xx-cx)**2 + (yy-cy)**2 <= (4.5*radius)**2))

    # 3. Grow into neighboring, fainter pixels with related hue only.
    weak = ((hue_distance(h, hue_center) <= tolerance) &
            (s >= weak_sat) & (v >= local_val) & near)
    # Strong related pixels may be darker; do not blindly include the
    # entire original seed (it may contain a reflection).
    related = ((hue_distance(h, hue_center) <= tolerance) &
               (s >= max(threshold, 100)) & (v >= min_val) & near)
    grown = (weak | related).astype(np.uint8) * 255 if adaptive else seed_mask.copy()
    # Small beads use less filtering so their real boundaries survive.
    effective_cleanup = min(cleanup, max(1, int(radius/14)))
    grown = cv2.morphologyEx(grown, cv2.MORPH_OPEN, disk(effective_cleanup))
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, disk(1))

    # Keep only the connected region overlapping the original core.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    overlap = np.bincount(labels[core], minlength=n)
    overlap[0] = 0
    if not np.any(overlap):
        return None, grown, "Adaptive segmentation lost seed"
    component = (labels == np.argmax(overlap)).astype(np.uint8) * 255
    cs = contours_of(component)
    if not cs:
        return None, component, "No bead contour"
    contour = max(cs, key=cv2.contourArea)
    # Fill enclosed specular highlights, without forcing a circle.
    final = np.zeros_like(component)
    cv2.drawContours(final, [contour], -1, 255, cv2.FILLED)
    # 4. Repair modest inward notches from refraction/underexposure.
    # A convex hull is NOT a circle fit. It preserves outer support points,
    # but cannot recover unseen outer edges and can hide real concavities.
    # Limit repair to modest defects; larger defects remain invalid.
    raw_area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    raw_solidity = raw_area / max(hull_area, 1)
    repaired_fraction = 0.0
    if repair and 0.86 <= raw_solidity < 0.995:
        hull_mask = np.zeros_like(final)
        cv2.drawContours(hull_mask, [hull], -1, 255, cv2.FILLED)
        missing = cv2.bitwise_and(hull_mask, cv2.bitwise_not(final))
        depth = cv2.distanceTransform(cv2.bitwise_not(final), cv2.DIST_L2, 5)
        max_depth = float(depth[missing > 0].max()) if np.any(missing) else 0.0
        if max_depth <= 0.42 * radius:
            repaired_fraction = (hull_area-raw_area)/max(hull_area, 1)
            final = hull_mask
            contour = hull
    area = cv2.contourArea(contour)
    x, y, w, bh = cv2.boundingRect(contour)
    solidity = raw_solidity
    result = measure(final)
    if result is None or area < MIN_AREA:
        return None, final, "Contour too small"
    mw, mh, center = result
    fill = area / max(w*bh, 1)
    warnings = []
    if x <= 1 or y <= 1 or x+w >= width-1 or y+bh >= height-1:
        warnings.append("ROI clipped")
    if (solidity < 0.93 and repaired_fraction == 0) or fill < 0.64:
        warnings.append("Irregular outline")
    if w > 1.22*mw or bh > 1.22*mh:
        warnings.append("Possible reflection")
    if adaptive and abs(hue_vector) < 0.55:
        warnings.append("Mixed core colors")
    # This is a quality heuristic, not a guarantee of complete visibility.
    data = dict(contour=contour, box=(x,y,w,bh), width=mw, height=mh,
                area=area, center=center, solidity=solidity,
                hue=hue_center, effective_cleanup=effective_cleanup,
                repaired_fraction=repaired_fraction, pale_mode=pale_mode,
                valid=not warnings, seed_threshold=threshold, adaptive=bool(adaptive))
    return data, final, "; ".join(warnings) if warnings else "OK"


def choose_segmentation(roi, settings, previous_center=None, locked=None):
    """Compare the two V3 algorithms before baseline; never switch afterward.

    settings: saturation, brightness, cleanup, faint saturation, hue tolerance,
              mode (0=standard, 1=adaptive, 2=auto), pale seed, repair.
    locked: (adaptive flag, actual seed threshold) or None.
    """
    sat, val, cleanup, weak, hue, mode, pale, repair = settings

    def run(adaptive, seed=None):
        return detect_bead(roi, sat, val, cleanup, weak, hue, adaptive,
                           pale, repair, previous_center=previous_center,
                           seed_threshold=seed)

    if locked is not None:
        return run(*locked)
    if mode != 2:
        return run(mode)

    standard = run(0)
    adaptive = run(1)
    s, a = standard[0], adaptive[0]
    sg = s is not None and s['valid']
    ag = a is not None and a['valid']
    if sg and not ag:
        return standard
    if ag and not sg:
        # If the base contour exists, do not accept a much larger blob
        # solely because its shape-quality score is better.
        if s is not None and (a['area'] > 1.55*s['area'] or
                              np.linalg.norm(np.array(a['center'])-s['center']) >
                              0.40*max(s['width'],s['height'])):
            return standard
        return adaptive
    if sg and ag:
        # Prefer the conservative mask unless adaptive growth fills a
        # meaningful missing region without excessive expansion.
        ratios = np.array([a['width']/s['width'], a['height']/s['height']])
        growth = a['area']/s['area']
        shift = np.linalg.norm(np.array(a['center'])-s['center'])
        if (1.04 <= growth <= 1.30 and np.all(ratios >= 0.90) and
                np.all(ratios <= 1.20) and
                shift <= 0.20*max(s['width'],s['height']) and
                a['solidity'] >= s['solidity']-0.02 and
                a['repaired_fraction'] <= s['repaired_fraction']+0.03):
            return adaptive
        return standard
    # Neither method is valid: show a diagnostic contour, not strain.
    return standard if s is not None else adaptive


def text(image, message, y, color=(255,255,255)):
    cv2.putText(image, message, (20,y), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (0,0,0), 4, cv2.LINE_AA)
    cv2.putText(image, message, (20,y), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 1, cv2.LINE_AA)


def main():
    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)
    try:
        if not cap.isOpened():
            raise RuntimeError("Camera not found")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("Camera read failed")
        rx, ry, rw, rh = cv2.selectROI("Select Gripping Area", frame, True, False)
        cv2.destroyWindow("Select Gripping Area")
        if not rw or not rh:
            return
        window = "Colored Bead Mask"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        controls = [("Min saturation",80,255), ("Min brightness",75,255),
                    ("Artifact removal",2,5), ("Faint saturation",15,100),
                    ("Hue tolerance",14,32), ("Mode 0Std 1Adapt 2Auto",2,2),
                    ("Pale seed",35,80), ("Repair notches",1,1)]
        for name, value, maximum in controls:
            cv2.createTrackbar(name, window, value, maximum, lambda _: None)
        baseline = None
        locked_method = None
        acquisition_method = None
        trial_invalid = False
        recent = BaselineBuffer()
        smooth = deque(maxlen=LIVE_FRAMES)
        previous_settings = None
        previous_center = None
        lost_frames = 0
        output_dir = Path(__file__).resolve().parent / "captures"
        output_dir.mkdir(exist_ok=True)
        print("B = baseline | R = reset | S = save images | Q = quit")
        while True:
            ret, raw = cap.read()
            if not ret:
                print("Camera read failed")
                break
            frame = raw.copy()
            roi = raw[ry:ry+rh, rx:rx+rw]
            settings = tuple(cv2.getTrackbarPos(name, window) for name,_,_ in controls)
            if previous_settings is not None and settings != previous_settings:
                baseline = None; locked_method = None; acquisition_method = None
                trial_invalid = False; lost_frames = 0
                recent.clear(); smooth.clear(); previous_center = None
                print("Settings changed: reset baseline")
            previous_settings = settings
            # Hold the provisional method during acquisition, too. Otherwise
            # auto selection can alternate between standard and adaptive.
            active_method = locked_method if locked_method is not None else acquisition_method
            d, mask, status = choose_segmentation(roi, settings, previous_center, active_method)
            good = d is not None and d['valid'] and not trial_invalid
            if good:
                method = (int(d['adaptive']), d['seed_threshold'])
                if method != acquisition_method:
                    recent.clear(); smooth.clear()
                    acquisition_method = method
            if trial_invalid:
                status = 'Trial lost: release bead, then R and B'
            display_roi = frame[ry:ry+rh, rx:rx+rw]
            if d is not None:
                color = (0,255,0) if good else (0,165,255)
                cv2.drawContours(display_roi, [d['contour']], -1, color, 2)
                x,y,w,h = d['box']
                cv2.rectangle(display_roi, (x,y), (x+w-1,y+h-1), (255,0,0), 1)
                cx,cy = d['center']
                cv2.circle(display_roi, (cx,cy), 3, (0,0,255), -1)
                # Draw actual center chords for visualization (the displayed
                # measurements are medians over multiple neighboring chords).
                xs = np.flatnonzero(mask[cy]); ys = np.flatnonzero(mask[:,cx])
                if xs.size:
                    cv2.line(display_roi, (int(xs[0]),cy), (int(xs[-1]),cy), (0,255,255), 2)
                if ys.size:
                    cv2.line(display_roi, (cx,int(ys[0])), (cx,int(ys[-1])), (255,255,0), 2)
            if good:
                lost_frames = 0
                previous_center = np.array(d['center'])
                values = (d['width'], d['height'], d['area'])
                if baseline is None:
                    recent.append((*values, *d['center']))
                smooth.append(values)
                w,h,a = np.median(np.array(smooth), axis=0)
                lines = [f"Width: {w:.1f} px", f"Height: {h:.1f} px",
                         f"Area: {a:.0f} px^2", f"Aspect ratio: {w/h:.3f}",
                         f"Raw solidity: {d['solidity']:.3f}",
                         ("Adaptive" if d['adaptive'] else "Standard") +
                         (" | LOCKED" if locked_method is not None else " | acquiring"),
                         f"Repair: {100*d['repaired_fraction']:.1f}% | " + ("Pale seed" if d['pale_mode'] else "Normal seed")]
                if baseline is None:
                    count = min(len(recent), BASELINE_FRAMES)
                    if count == BASELINE_FRAMES:
                        lines.append("B: baseline READY" if recent.baseline() is not None else "Hold bead still: baseline unstable")
                    else:
                        lines.append(f"B: baseline ({count}/{BASELINE_FRAMES} valid frames)")
                else:
                    w0,h0,a0 = baseline
                    lines += [f"Compression: {100*(w0-w)/w0:.2f}%",
                              f"Lateral expansion: {100*(h-h0)/h0:.2f}%",
                              f"Area change: {100*(a-a0)/a0:.2f}%"]
                for i,line in enumerate(lines):
                    text(frame,line,35+30*i)
            else:
                smooth.clear()
                # Keep short gaps in the rolling acquisition window, not
                # invalid measurements. Never mix segmentation methods.
                if baseline is None:
                    recent.append(None)
                lost_frames += 1
                if lost_frames >= MAX_ACQUISITION_MISSES:
                    previous_center = None
                    if locked_method is not None:
                        trial_invalid = True
                    else:
                        acquisition_method = None
                        recent.clear()
                text(frame, "MEASUREMENT INVALID", 35, (0,0,255))
                text(frame, status, 65, (0,165,255))
                text(frame, "Release bead and press R" if trial_invalid else (f"Acquiring: {min(len(recent), BASELINE_FRAMES)}/{BASELINE_FRAMES} valid frames" if baseline is None else "Tracking paused"), 95)
            cv2.rectangle(frame, (rx,ry), (rx+rw-1,ry+rh-1), (0,255,255),1)
            cv2.imshow("BE5700 Bead Tracking",frame)
            cv2.imshow(window,mask)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('b'):
                if baseline is not None:
                    print('Baseline already locked. Release bead and press R for a new trial.')
                elif good and len(recent) >= BASELINE_FRAMES:
                    center = recent.baseline()
                    if center is None:
                        print("Baseline unstable: hold bead stationary and uncompressed")
                    else:
                        baseline = center; locked_method = acquisition_method; smooth.clear()
                        print(f"Locked segmentation: {'Adaptive' if locked_method[0] else 'Standard'}, seed={locked_method[1]}")
                        print(f"Baseline: {baseline[0]:.1f} x {baseline[1]:.1f} px")
                else:
                    print("Need 15 valid frames within the last 25; hold bead stationary")
            elif key == ord('r'):
                baseline = None; previous_center = None
                locked_method = None; acquisition_method = None; trial_invalid = False; lost_frames = 0
                recent.clear(); smooth.clear(); print("Baseline reset")
            elif key == ord('s'):
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                for name,image in [('raw',raw),('tracking',frame),('mask',mask)]:
                    cv2.imwrite(str(output_dir/f'{name}_{stamp}.png'),image)
                print(f"Saved images to {output_dir}")
            elif key in (ord('q'),27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()

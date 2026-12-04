import os, json, math, tempfile
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_PATH = r'C:\Varun\Pictures\1787906877087.png'
SCRATCH_DIR = os.path.join(tempfile.gettempdir(), 'living-ascii-portrait')
OUT_JS = os.path.join(ROOT_DIR, 'portrait-data.js')

COLS = 220
ROWS = 92
W, H = 1024, 576
CW = W / COLS
CH = H / ROWS

# Portrait placement on the 1024x576 canvas (leaves dramatic dark negative space on left)
SCALE = 0.43
X_OFF = 430.0
Y_CROP = 46.0

def map_pt(pt):
    return (X_OFF + pt[0] * SCALE, (pt[1] - Y_CROP) * SCALE)

def map_poly(pts):
    return [map_pt(p) for p in pts]

# Region IDs
R_HAIR = 1
R_FACE = 2
R_EYE_L = 3
R_EYE_R = 4
R_BINDI = 5
R_HAND = 6
R_BODY = 7

# Exact polygon helpers
def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi):
            inside = not inside
        j = i
    return inside

def dist_to_poly_edges(x, y, poly):
    min_d = 1e9
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-9:
            d = math.hypot(x - x1, y - y1)
        else:
            t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
            d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
        if d < min_d:
            min_d = d
    return min_d

# Polygons traced from the 1086x1448 source portrait and mapped to 1024x576
ORIG_SUBJECT = [
    (360, 108), (450, 92), (555, 94), (655, 108), (745, 145),
    (798, 200), (850, 275), (892, 365), (916, 465), (928, 560),
    (910, 645), (868, 705), (862, 785), (840, 860), (816, 888),
    (838, 945), (805, 985), (762, 1018), (742, 1085), (750, 1138),
    (785, 1152), (895, 1192), (1015, 1248), (1086, 1295), (1086, 1448),
    (0, 1448), (0, 1270), (75, 1230), (190, 1190), (305, 1152),
    (335, 1135), (342, 1085), (308, 1015), (256, 955), (250, 905),
    (264, 878), (235, 835), (226, 765), (232, 708), (190, 682),
    (160, 600), (148, 515), (170, 410), (196, 305), (236, 210),
    (295, 145)
]

ORIG_FACE = [
    (345, 395), (415, 352), (515, 336), (630, 344), (718, 385),
    (770, 465), (785, 565), (792, 675), (815, 700), (854, 725),
    (852, 790), (830, 855), (800, 875), (782, 895), (762, 975),
    (715, 1075), (638, 1152), (535, 1180), (430, 1150), (355, 1072),
    (305, 970), (282, 885), (250, 855), (234, 790), (236, 718),
    (272, 695), (286, 595), (300, 490)
]

ORIG_BODY = [
    (305, 1152), (336, 1080), (385, 1110), (430, 1150), (535, 1180),
    (638, 1152), (715, 1085), (750, 1078), (785, 1142), (895, 1190),
    (1015, 1248), (1086, 1295), (1086, 1448), (0, 1448), (0, 1270),
    (75, 1230), (190, 1190)
]

SUBJECT_POLY = map_poly(ORIG_SUBJECT)
FACE_POLY = map_poly(ORIG_FACE)
BODY_POLY = map_poly(ORIG_BODY)

# Eye definitions (almond apertures) mapped from source photo
ex_l, ey_l = map_pt((414.0, 668.0))
ex_r, ey_r = map_pt((668.0, 664.0))
EYE_L = {'cx': ex_l, 'cy': ey_l, 'rx': 63.0 * SCALE, 'ry': 25.5 * SCALE, 'tilt': 0.03}
EYE_R = {'cx': ex_r, 'cy': ey_r, 'rx': 64.0 * SCALE, 'ry': 25.5 * SCALE, 'tilt': -0.03}

FACE_CENTER = map_pt((543.0, 720.0))

def eye_local_coords(x, y, eye):
    dx = x - eye['cx']
    dy = y - eye['cy']
    ct, st = math.cos(eye['tilt']), math.sin(eye['tilt'])
    rx_p = dx * ct + dy * st
    ry_p = -dx * st + dy * ct
    u = rx_p / eye['rx']
    v = ry_p / eye['ry']
    if abs(u) >= 1.0:
        return None
    max_v = (1.0 - u * u) ** 0.70
    if abs(v) <= max_v:
        return (u, v / (max_v + 1e-6), max_v)
    return None

# Load, resize, and place portrait onto 1024x576 black canvas
src_img = Image.open(IMG_PATH).convert('RGB')
new_w = int(round(src_img.width * SCALE))
new_h = int(round(src_img.height * SCALE))
resized_img = src_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

canvas_rgb = Image.new('RGB', (W, H), (0, 0, 0))
canvas_rgb.paste(resized_img, (int(round(X_OFF)), -int(round(Y_CROP * SCALE))))

rgb_arr = np.array(canvas_rgb, dtype=float)
raw_arr = np.array(canvas_rgb.convert('L'), dtype=float)
sm_arr = gaussian_filter(raw_arr, sigma=1.4)
local_mean = gaussian_filter(raw_arr, sigma=5.5)
detail_arr = raw_arr - local_mean

# Rich ASCII density ramp matching reference aesthetic
RAMP = " .,:;-~=+*!?#%@08&$"

cells = []
mask_img = canvas_rgb.copy()
mdraw = ImageDraw.Draw(mask_img)

# Preview render
prev = Image.new('RGB', (1280, 720), (0, 0, 0))
pdraw = ImageDraw.Draw(prev)
font = None
for font_path in [
    r'C:\Windows\Fonts\consola.ttf',
    '/System/Library/Fonts/Menlo.ttc',
    '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
]:
    if os.path.exists(font_path):
        try:
            font = ImageFont.truetype(font_path, int(720 / ROWS * 1.08))
            break
        except Exception:
            pass
if font is None:
    font = ImageFont.load_default()
sx_p, sy_p = 1280 / COLS, 720 / ROWS

region_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
x_min_img = X_OFF
x_max_img = X_OFF + new_w
head_cx, head_cy = map_pt((543.0, 520.0))

for r in range(ROWS):
    y0, y1 = int(r * CH), max(int(r * CH) + 1, int((r + 1) * CH))
    cy = (r + 0.5) * CH
    for c in range(COLS):
        x0, x1 = int(c * CW), max(int(c * CW) + 1, int((c + 1) * CW))
        cx = (c + 0.5) * CW

        if not point_in_poly(cx, cy, SUBJECT_POLY):
            continue

        val_sm = sm_arr[y0:y1, x0:x1].mean()
        val_raw = raw_arr[y0:y1, x0:x1].mean()
        val_p90 = np.percentile(raw_arr[y0:y1, x0:x1], 90)
        val_det = detail_arr[y0:y1, x0:x1].mean()
        rgb_cell = rgb_arr[y0:y1, x0:x1].mean(axis=(0, 1))
        raw_v = 0.50 * val_sm + 0.35 * val_raw + 0.15 * val_p90

        el = eye_local_coords(cx, cy, EYE_L)
        er = eye_local_coords(cx, cy, EYE_R)

        region = R_HAIR
        extra = {}

        if el is not None:
            region = R_EYE_L
            extra = {'u': round(el[0], 3), 'v': round(el[1], 3), 'mv': round(el[2], 3)}
        elif er is not None:
            region = R_EYE_R
            extra = {'u': round(er[0], 3), 'v': round(er[1], 3), 'mv': round(er[2], 3)}
        elif point_in_poly(cx, cy, BODY_POLY):
            region = R_BODY
        elif point_in_poly(cx, cy, FACE_POLY):
            region = R_FACE
        else:
            region = R_HAIR

        d_subj = dist_to_poly_edges(cx, cy, SUBJECT_POLY)

        # Region-specific tone shaping
        if region == R_HAIR:
            # Suppress flat warm-brown wall pixels near the hair boundary
            warmth = rgb_cell[0] - rgb_cell[2]
            if warmth > 4.0 and val_det < 3.5:
                continue
            edge_fade = min(1.0, d_subj / 8.0)
            v = max(0.0, (raw_v - 3.5) * 2.75 + val_det * 3.1)
            v = min(255.0, ((v / 255.0) ** 0.74 * 255.0) * (0.45 + 0.55 * edge_fade)) if v > 0 else 0.0
            threshold = 9.5
        elif region in (R_EYE_L, R_EYE_R):
            # Include EVERY cell inside the eye socket so blinking/tracking animates seamlessly
            v = min(255.0, max(0.0, (raw_v - 7.0) * 1.38))
            threshold = -1.0
        elif region == R_BODY:
            # Smooth horizontal vignette on outer shoulder edges so shirt melts cleanly into black
            edge_l = max(0.0, min(1.0, (cx - (x_min_img + 4)) / 65.0))
            edge_r = max(0.0, min(1.0, ((x_max_img - 4) - cx) / 65.0))
            vig = (edge_l * edge_r) ** 0.75
            v = max(0.0, (raw_v - 6.0) * 2.25 + val_det * 1.4)
            v = min(255.0, ((v / 255.0) ** 0.78 * 255.0) * vig) if v > 0 else 0.0
            threshold = 10.5
        else:
            # Face + beard: smooth skin shading with crisp beard and facial feature contrast
            v = max(0.0, (raw_v - 5.0) * 1.24 + val_det * 0.65)
            v = min(238.0, (v / 255.0) ** 0.88 * 242.0) if v > 0 else 0.0
            threshold = 10.0

        if v < threshold:
            continue

        # Hair metadata: strand ID, zone, and anchor weight (gentle breeze for curly hair)
        hw = 0.0
        hs = 0
        hz = 0
        if region == R_HAIR:
            d_face = dist_to_poly_edges(cx, cy, FACE_POLY)
            w_dist = min(1.0, d_face / 55.0)
            hw = max(0.08, min(0.56, 0.12 + 0.44 * (w_dist ** 0.75)))
            angle = math.atan2(cy - head_cy, cx - head_cx)
            hz = 0 if cy < map_pt((0, 310))[1] else 2
            hs = int(((angle + math.pi) / (2 * math.pi)) * 16) % 16
            extra['edge'] = 1 if d_subj < 10.0 else 0

        idx = 0 if v < 10 else min(len(RAMP) - 1, max(1, int((v / 255.0) ** 0.90 * (len(RAMP) - 1))))
        lum = int(min(255, 0 if v < 10 else (50 + v * 0.82)))

        if region in (R_EYE_L, R_EYE_R):
            u_int = int(round(extra['u'] * 100))
            v_int = int(round(extra['v'] * 100))
        else:
            u_int = extra.get('edge', 0)
            v_int = 0

        cells.append([c, r, idx, lum, region, int(round(hw * 100)), hs, hz, u_int, v_int])
        region_counts[region] += 1

        if idx > 0:
            pdraw.text((c * sx_p, r * sy_p), RAMP[idx], fill=(lum, lum, lum), font=font)

        colors = {
            R_HAIR: (40, 140, 255) if hz == 0 else (0, 220, 220),
            R_FACE: (255, 200, 80),
            R_EYE_L: (80, 255, 110),
            R_EYE_R: (80, 255, 110),
            R_BINDI: (255, 40, 80),
            R_HAND: (230, 110, 255),
            R_BODY: (170, 170, 170),
        }
        col_rgb = colors[region]
        if idx > 0 or region in (R_EYE_L, R_EYE_R):
            mdraw.rectangle([x0, y0, x0 + 3, y0 + 4], fill=col_rgb)

os.makedirs(SCRATCH_DIR, exist_ok=True)
prev.save(os.path.join(SCRATCH_DIR, 'ascii_preview_tuned.png'))
mask_img.save(os.path.join(SCRATCH_DIR, 'mask_preview.png'))

payload = {
    'cols': COLS,
    'rows': ROWS,
    'srcW': W,
    'srcH': H,
    'ramp': RAMP,
    'faceCenter': [FACE_CENTER[0] / W, FACE_CENTER[1] / H],
    'eyes': {
        'left': {'cx': EYE_L['cx'] / W, 'cy': EYE_L['cy'] / H, 'rx': EYE_L['rx'] / W, 'ry': EYE_L['ry'] / H},
        'right': {'cx': EYE_R['cx'] / W, 'cy': EYE_R['cy'] / H, 'rx': EYE_R['rx'] / W, 'ry': EYE_R['ry'] / H},
    },
    'cells': cells
}

with open(OUT_JS, 'w', encoding='utf-8') as f:
    f.write('// Auto-generated ASCII portrait data (220x92 grid)\n')
    f.write('window.PORTRAIT_DATA = ')
    json.dump(payload, f, separators=(',', ':'))
    f.write(';\n')

print('Total cells exported:', len(cells))
print('Region breakdown:', region_counts)
print('JS size (KB):', round(os.path.getsize(OUT_JS) / 1024, 1))
print('Preview saved to:', SCRATCH_DIR)

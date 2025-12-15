from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import threading
import time

app = Flask(__name__)

# -----------------------
# Camera and globals
# -----------------------
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise RuntimeError("Could not open camera. Make sure a camera is connected and accessible.")

# Shared state for UI (thread-safe)
state_lock = threading.Lock()
state = {
    "color_name": "None",
    "rgb": [0, 0, 0],
    "hsv": [0, 0, 0],
    "hex": "#000000",
    "bbox": None,          # [x,y,w,h] or None
    "object_area": 0,
    "timestamp": time.time()
}

# Exponential moving average for color smoothing
ema_rgb = np.array([0.0, 0.0, 0.0])
ema_alpha = 0.25  # smoothing factor

# Tracking toggle and settings
ENABLE_BOUNDING_BOX = True
MIN_OBJECT_AREA = 2000  # minimum contour area to consider as object

# -----------------------
# Utilities
# -----------------------
def rgb_to_hex(rgb_tuple):
    r, g, b = rgb_tuple
    return "#{:02x}{:02x}{:02x}".format(int(r), int(g), int(b))

def classify_color_from_hue(h):
    # h in degrees [0,179] (OpenCV)
    if h < 10 or h > 170:
        return "Red"
    if 10 <= h < 20:
        return "Orange"
    if 20 <= h < 35:
        return "Yellow"
    if 35 <= h < 85:
        return "Green"
    if 85 <= h < 130:
        return "Blue"
    if 130 <= h < 170:
        return "Purple"
    return "Unknown"

# -----------------------
# Detection pipeline
# -----------------------
def detect_and_annotate(frame):
    global ema_rgb

    # downsize for faster processing while preserving original for overlay
    display = frame.copy()
    small = cv2.resize(frame, (0,0), fx=0.6, fy=0.6)
    blur = cv2.GaussianBlur(small, (7,7), 0)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

    # Adaptive/combined thresholding to find objects even on different backgrounds
    # Use a combination: edge + brightness threshold
    edges = cv2.Canny(gray, 50, 150)
    _,thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    combined = cv2.bitwise_or(thresh, edges)

    # Find contours (use small copy coordinates scale back later)
    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_cnt = None
    best_area = 0
    for c in contours:
        area = cv2.contourArea(c)
        if area > best_area:
            best_area = area
            best_cnt = c

    detected_color_name = "None"
    detected_rgb = [0,0,0]
    detected_hsv = [0,0,0]
    bbox = None
    object_area = 0

    if best_cnt is not None and best_area > MIN_OBJECT_AREA * 0.5:  # area in small-image scale
        # scale contour back to original image size
        scale_x = frame.shape[1] / float(small.shape[1])
        scale_y = frame.shape[0] / float(small.shape[0])

        # bounding rect on small image then scale
        x, y, w, h = cv2.boundingRect(best_cnt)
        x = int(x * scale_x)
        y = int(y * scale_y)
        w = int(w * scale_x)
        h = int(h * scale_y)
        object_area = w*h

        # Ensure bbox within frame
        x = max(0, x); y = max(0, y)
        w = min(w, display.shape[1]-x)
        h = min(h, display.shape[0]-y)

        if w > 5 and h > 5:
            roi = frame[y:y+h, x:x+w]

            # compute robust color sampling:
            #  - take center region (avoid edges) and a few random samples
            ch, cw = roi.shape[:2]
            if ch > 10 and cw > 10:
                cx1, cy1 = int(cw*0.25), int(ch*0.25)
                cx2, cy2 = int(cw*0.75), int(ch*0.75)
                center_patch = roi[cy1:cy2, cx1:cx2]

                # Also compute a mask for non-dark pixels to avoid shadows
                hsv_patch = cv2.cvtColor(center_patch, cv2.COLOR_BGR2HSV)
                v_mask = hsv_patch[:,:,2] > 30
                if v_mask.sum() == 0:
                    # fallback to whole roi
                    sample = roi
                    hsv_sample = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)
                else:
                    sample = center_patch
                    hsv_sample = hsv_patch

                # average in BGR and HSV
                avg_bgr = np.mean(sample.reshape(-1,3), axis=0)
                avg_hsv = np.mean(hsv_sample.reshape(-1,3), axis=0)

                # EMA smoothing for rgb
                ema_rgb = ema_rgb * (1 - ema_alpha) + avg_bgr[::-1] * ema_alpha  # convert BGR->RGB by reversing
                sm_rgb = ema_rgb
                sm_h = avg_hsv[0]  # hue average
                sm_h = float(sm_h)

                detected_rgb = [int(sm_rgb[0]), int(sm_rgb[1]), int(sm_rgb[2])]
                detected_hsv = [float(sm_h), float(avg_hsv[1]), float(avg_hsv[2])]
                detected_color_name = classify_color_from_hue(sm_h)
                bbox = [int(x), int(y), int(w), int(h)]

                # Draw bounding box / crosshair if enabled
                if ENABLE_BOUNDING_BOX:
                    cv2.rectangle(display, (x,y), (x+w, y+h), (255,255,255), 2)
                    cx = x + w//2
                    cy = y + h//2
                    cv2.drawMarker(display, (cx, cy), (255,255,255), cv2.MARKER_CROSS, 20, 2)

                # Put text overlay (name + hex)
                hexcode = rgb_to_hex(detected_rgb)
                cv2.putText(display, f"Color: {detected_color_name}", (x, max(20, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)
                # small color swatch on top-left of bbox
                sw = 40
                sw_x = x + 5
                sw_y = y + 5
                sw_bgr = (int(avg_bgr[0]), int(avg_bgr[1]), int(avg_bgr[2]))
                cv2.rectangle(display, (sw_x, sw_y), (sw_x+sw, sw_y+sw), sw_bgr, -1)
            # end if roi size
    # end if best_cnt

    # update shared state
    with state_lock:
        state['color_name'] = detected_color_name
        state['rgb'] = detected_rgb
        state['hsv'] = detected_hsv
        state['hex'] = rgb_to_hex(detected_rgb)
        state['bbox'] = bbox
        state['object_area'] = object_area
        state['timestamp'] = time.time()

    return display

# -----------------------
# Frame generator used by /video_feed
# -----------------------
def generate_frames():
    while True:
        success, frame = camera.read()
        if not success:
            # try to reopen camera briefly
            time.sleep(0.1)
            continue

        annotated = detect_and_annotate(frame)
        ret, buffer = cv2.imencode('.jpg', annotated)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# -----------------------
# Flask routes
# -----------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/current_color')
def current_color():
    # returns latest detected color info as JSON
    with state_lock:
        return jsonify({
            "color_name": state['color_name'],
            "rgb": state['rgb'],
            "hsv": state['hsv'],
            "hex": state['hex'],
            "bbox": state['bbox'],
            "object_area": state['object_area'],
            "timestamp": state['timestamp']
        })

# -----------------------
# Control route for toggles (optional, used by UI)
# -----------------------
@app.route('/set_options', methods=['POST'])
def set_options():
    global ENABLE_BOUNDING_BOX
    data = request.json or {}
    with state_lock:
        if 'enable_bbox' in data:
            ENABLE_BOUNDING_BOX = bool(data['enable_bbox'])
    return jsonify({"status": "ok", "enable_bbox": ENABLE_BOUNDING_BOX})

if __name__ == '__main__':
    # For production, use gunicorn and configure camera access accordingly.
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)

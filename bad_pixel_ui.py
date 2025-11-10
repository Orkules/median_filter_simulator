from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
import threading
import time
import base64
from io import BytesIO

app = Flask(__name__)

# Global variables for stream configuration
rtsp_url = "rtsp://192.168.0.108:9079/vis"
median_kernel_size = 3
is_streaming = False
cap = None

def get_frame():
    """Get frame from RTSP stream and apply median filter"""
    global cap, rtsp_url, median_kernel_size
    
    if cap is None or not cap.isOpened():
        return None, None
    
    ret, frame = cap.read()
    if not ret:
        return None, None
    
    # Apply median filter
    filtered_frame = cv2.medianBlur(frame, median_kernel_size)
    
    # Resize frames for display
    height, width = frame.shape[:2]
    display_width = 640
    display_height = int(height * display_width / width)
    
    frame_resized = cv2.resize(frame, (display_width, display_height))
    filtered_resized = cv2.resize(filtered_frame, (display_width, display_height))
    
    return frame_resized, filtered_resized

def encode_frame(frame):
    """Encode frame to base64 for HTML display"""
    if frame is None:
        return ""
    
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Encode to JPEG
    _, buffer = cv2.imencode('.jpg', frame_rgb, [cv2.IMWRITE_JPEG_QUALITY, 80])
    
    # Convert to base64
    encoded = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{encoded}"

@app.route('/')
def index():
    """Main page with video display and controls"""
    return render_template('index.html')

@app.route('/start_stream', methods=['POST'])
def start_stream():
    """Start RTSP stream"""
    global cap, rtsp_url, is_streaming
    
    data = request.get_json()
    rtsp_url = data.get('rtsp_url', rtsp_url)
    
    if cap is not None:
        cap.release()
    
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        return jsonify({'success': False, 'error': 'Could not open RTSP stream'})
    
    is_streaming = True
    return jsonify({'success': True, 'message': 'Stream started successfully'})

@app.route('/stop_stream', methods=['POST'])
def stop_stream():
    """Stop RTSP stream"""
    global cap, is_streaming
    
    if cap is not None:
        cap.release()
        cap = None
    
    is_streaming = False
    return jsonify({'success': True, 'message': 'Stream stopped'})

@app.route('/update_filter', methods=['POST'])
def update_filter():
    """Update median filter kernel size"""
    global median_kernel_size
    
    data = request.get_json()
    median_kernel_size = int(data.get('kernel_size', 3))
    
    # Ensure kernel size is odd
    if median_kernel_size % 2 == 0:
        median_kernel_size += 1
    
    return jsonify({'success': True, 'kernel_size': median_kernel_size})

@app.route('/get_frame')
def get_frame_route():
    """Get current frame for display"""
    if not is_streaming or cap is None:
        return jsonify({'original': "", 'filtered': ""})
    
    original, filtered = get_frame()
    
    return jsonify({
        'original': encode_frame(original),
        'filtered': encode_frame(filtered)
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

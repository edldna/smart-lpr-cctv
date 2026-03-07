from flask import Flask, render_template, Response
import time
import json

app = Flask(__name__, template_folder="../templates")
# Receberá a referência das câmeras no main.py
cameras_ref = [] 

def init_app(cameras):
    global cameras_ref
    cameras_ref = cameras
    return app

@app.route('/')
def index():
    return render_template('index.html')

def gen(camera):
    while True:
        frame = camera.get_jpeg_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.05)

@app.route('/video_feed/<int:camera_id>')
def video_feed(camera_id: int):
    if 0 <= camera_id < len(cameras_ref):
        return Response(
            gen(cameras_ref[camera_id]),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )
    return "Câmera não encontrada", 404

@app.route('/status')
def status():
    data = []
    for cam in cameras_ref:
        with cam.lock:
            has_frame = cam.jpeg_frame is not None
        data.append({
            "name":      cam.name,
            "streaming": has_frame,
            "tracked":   len(cam.tracker._tracked_vehicles),
        })
    return Response(json.dumps(data, ensure_ascii=False),
                    content_type='application/json; charset=utf-8')

@app.route('/favicon.ico')
def favicon():
    return '', 204

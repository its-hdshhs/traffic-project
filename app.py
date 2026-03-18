from flask import Flask, jsonify, Response
from detection.detector import generate_frames
from services.traffic_service import get_traffic_data

app = Flask(__name__)


@app.route("/traffic")
def traffic():
    return jsonify(get_traffic_data())


@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(port=5000, debug=True)
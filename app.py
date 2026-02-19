from flask import Flask, render_template, jsonify, request
import subprocess
import json
import sys
import os
import signal

app = Flask(__name__)

process = None

@app.route("/")
def index():
    with open("config.json") as f:
        config = json.load(f)

    return render_template("index.html", config=config)

@app.route("/start", methods=["GET"])
def start():

    global process

    print("START BUTTON PRESSED")

    if process is None:

        script_path = os.path.join(os.getcwd(), "gesture_service.py")

        process = subprocess.Popen(
            [sys.executable, script_path],
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP
        )

        return jsonify({"status": "started"})

    return jsonify({"status": "already_running"})

@app.route("/stop", methods=["GET"])
def stop():

    global process

    print("STOP BUTTON PRESSED")

    if process is not None:

        try:
            process.send_signal(signal.CTRL_BREAK_EVENT)
            process.terminate()
            process.kill()
        except Exception as e:
            print("Error stopping:", e)

        process = None

        return jsonify({"status": "stopped"})

    return jsonify({"status": "not_running"})

@app.route("/retrain", methods=["GET"])
def retrain():

    print("TRAIN BUTTON PRESSED")

    subprocess.run([sys.executable, "train_model.py"])

    return jsonify({"status": "trained"})

@app.route("/add_gesture", methods=["GET"])
def add_gesture():

    print("ADD GESTURE BUTTON PRESSED")

    subprocess.run([sys.executable, "data_collector.py"])

    return jsonify({"status": "gesture_added"})

@app.route("/modify_gesture", methods=["POST"])
def modify_gesture():

    data = request.get_json()

    gesture = data.get("gesture")
    action_type = data.get("type")
    action_value = data.get("value")

    config_path = os.path.join(os.getcwd(), "config.json")

    with open(config_path, "r") as f:
        config = json.load(f)

    new_action = {
        "type": action_type,
        "value": action_value
    }

    conflict_gesture = None

    for g, a in config.items():
        if a == new_action and g != gesture:
            conflict_gesture = g
            break

    if conflict_gesture:

        old_action = config[gesture]

        config[gesture] = new_action
        config[conflict_gesture] = old_action

        message = f"Swapped with {conflict_gesture}"

    else:
        config[gesture] = new_action
        message = "Updated"

    with open(config_path, "w") as f:
        json.dump(config, f, indent=4)

    return jsonify({
        "status": "ok",
        "message": message
    })

if __name__ == "__main__":
    print("Flask Server Starting...")
    app.run(debug=True)

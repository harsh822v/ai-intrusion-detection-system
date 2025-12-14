# import joblib
# import pandas as pd 
# from flask import Flask, request,jsonify

# app = Flask(__name__)

# model = joblib.load("model/ids_rf_model.pkl")
# encoder = joblib.load("model/target_encoder.pkl")

# # @app.route('/predict', methods = ['POST'])
# @app.route('/')
# def home():
#     return "AI-Based Intrusion Detection System is Running"

# @app.route("/preict", methods = ['POST'])
# def predict():
#     data = request.json
#     df = pd.DataFrame([data])
#     prediction = model.predict(df)
#     attack = encoder.inverse_tranform(prediction)[0]
#     return jsonify({"prediction":attack})

# if __name__ == "__main__":
#     app.run(debug = True)

from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

model = joblib.load("model/ids_rf_model.pkl")
encoder = joblib.load("model/target_encoder.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        src_bytes = int(request.form["src_bytes"])
        dst_bytes = int(request.form["dst_bytes"])
        count = int(request.form["count"])
        srv_count = int(request.form["srv_count"])

        # Dummy values for remaining features (required by model)
        data = {
            "duration": 0,
            "protocol_type": 1,
            "service": 20,
            "flag": 9,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "land": 0,
            "wrong_fragment": 0,
            "urgent": 0,
            "hot": 0,
            "num_failed_logins": 0,
            "logged_in": 1,
            "num_compromised": 0,
            "root_shell": 0,
            "su_attempted": 0,
            "num_root": 0,
            "num_file_creations": 0,
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": 0,
            "count": count,
            "srv_count": srv_count,
            "serror_rate": 0.0,
            "srv_serror_rate": 0.0,
            "rerror_rate": 0.0,
            "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0,
            "diff_srv_rate": 0.0,
            "srv_diff_host_rate": 0.0,
            "dst_host_count": 150,
            "dst_host_srv_count": 25,
            "dst_host_same_srv_rate": 0.17,
            "dst_host_diff_srv_rate": 0.03,
            "dst_host_same_src_port_rate": 0.17,
            "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0,
            "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0,
            "dst_host_srv_rerror_rate": 0.0
        }

        df = pd.DataFrame([data])
        pred = model.predict(df)
        prediction = encoder.inverse_transform(pred)[0]

    return render_template("index.html", prediction=prediction)

# if __name__ == "__main__":
    # app.run(debug=True)
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

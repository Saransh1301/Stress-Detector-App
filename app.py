from flask import Flask, render_template, request
import pickle
import numpy as np
import traceback

app = Flask(__name__)

# --- Load models & scalers (ensure files are present in the same folder) ---
try:
    student_model = pickle.load(open("student_model.pkl", "rb"))
except Exception as e:
    raise RuntimeError("Failed to load student_model.pkl: " + str(e))

try:
    student_scaler = pickle.load(open("student_scaler.pkl", "rb"))
except Exception as e:
    student_scaler = None
    print("Warning: student_scaler.pkl not loaded or not found. Will skip scaling for student model.", e)

try:
    working_model = pickle.load(open("working_model.pkl", "rb"))
except Exception as e:
    raise RuntimeError("Failed to load working_model.pkl: " + str(e))

try:
    working_scaler = pickle.load(open("working_scaler.pkl", "rb"))
except Exception as e:
    working_scaler = None
    print("Warning: working_scaler.pkl not loaded or not found. Will skip scaling for working model.", e)


# Helper to convert model class outputs into friendly labels + colors
def map_label_to_text_color(pred):
    # Adjust mapping if your labels are different
    if pred == 0:
        return "Low Stress \U0001F60C", "green"
    elif pred == 1:
        return "Moderate Stress \U0001F610", "orange"
    elif pred == 2:
        return "High Stress \U0001F623", "red"
    else:
        return f"Stress Level: {pred}", "black"


# Helper to maybe scale features
def maybe_scale(features, scaler):
    """
    features: list or array shape (n_features,)
    scaler: StandardScaler or None
    Returns: 2D array ready for model.predict
    """
    arr = np.array([features], dtype=float)
    if scaler is None:
        return arr
    # Safe-check: some sklearn versions provide n_features_in_
    try:
        n_in = getattr(scaler, "n_features_in_", None)
        if n_in is not None:
            if int(n_in) != arr.shape[1]:
                # scaler expects different number of features -> skip scaling and warn
                print(f"Scaler expects {n_in} features but got {arr.shape[1]}. Skipping scaler.")
                return arr
    except Exception:
        # if any issue checking scaler, skip scaling
        print("Could not check scaler expected feature count, skipping scaler.")
        return arr
    # If we reach here, scaler likely matches
    return scaler.transform(arr)


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/form/<user_type>")
def form(user_type):
    if user_type == "student":
        return render_template("student.html")
    elif user_type == "working":
        return render_template("working.html")
    else:
        return "Invalid user type", 400


@app.route("/predict/<user_type>", methods=["POST"])
def predict(user_type):
    try:
        if user_type == "student":
            # === IMPORTANT: these names must match the input 'name' attributes in student.html ===
            features = [
                float(request.form["sleep"]),
                float(request.form["study_hours"]),
                float(request.form["screen_time"]),
                float(request.form["social_activity"]),
                float(request.form["physical_activity"]),
                float(request.form["academic_pressure"]),
                float(request.form["diet_quality"]),
                float(request.form["attendance"]),
                float(request.form["class_participation"]),
                float(request.form["travel_time"])
            ]
            X = maybe_scale(features, student_scaler)
            pred = student_model.predict(X)[0]

        elif user_type == "working":
            # === names must match working.html ===
            features = [
                float(request.form["sleep"]),
                float(request.form["work_hours"]),
                float(request.form["screen_time"]),
                float(request.form["family_time"]),
                float(request.form["physical_activity"]),
                float(request.form["job_satisfaction"]),
                float(request.form["commute_time"]),
                float(request.form["work_pressure"]),
                float(request.form["diet_quality"]),
                float(request.form["social_support"])
            ]
            X = maybe_scale(features, working_scaler)
            pred = working_model.predict(X)[0]
        else:
            return "Invalid user type", 400

        label, color = map_label_to_text_color(pred)
        return render_template("result.html", stress_label=label, stress_color=color, user_type=user_type)

    except KeyError as ke:
        # a form field wasn't present
        missing = str(ke)
        tb = traceback.format_exc()
        print(tb)
        return f"Form field missing: {missing}. Make sure your HTML form input names match. (See server logs for traceback)", 400

    except ValueError as ve:
        tb = traceback.format_exc()
        print(tb)
        return f"Value error when converting inputs to float: {ve}. Check you entered numeric values. (See server logs for traceback)", 400

    except Exception as e:
        tb = traceback.format_exc()
        print(tb)
        return f"Unexpected error: {e}. Check server logs for full traceback.", 500


if __name__ == "__main__":
    # Use 0.0.0.0 if you want to access from other devices on local network
    app.run(debug=True)

from flask import Flask, render_template, request, redirect, session, jsonify, send_file
import sqlite3
import joblib
from dotenv import load_dotenv
import os
from datetime import datetime


from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from flask import send_file
import os


# ----------------- LOAD ENV -----------------
load_dotenv()

# ----------------- SETUP -----------------
app = Flask(__name__)
app.secret_key = "my_simple_secret"     # change later


# ----------------- LOAD ML MODEL -----------------
ml_model = joblib.load("model.pkl")


# ----------------- DATABASE -----------------
def get_db():
    return sqlite3.connect("crop_recommendation.db")


def setup_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    """)
    conn.commit()
    conn.close()

setup_db()


# ----------------- LOGIN PROTECTION -----------------
def login_required(func):
    def wrapper(*args, **kwargs):
        if "user" not in session:
            return redirect("/login")
        return func(*args, **kwargs)
    wrapper.__name__ = func.__name__
    return wrapper


# ----------------- ROOT -----------------
@app.route("/")
def root():
    return redirect("/login")


# ----------------- REGISTER -----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        try:
            conn.execute(
                "INSERT INTO users (username, password) VALUES (?, ?)",
                (username, password)
            )
            conn.commit()
            conn.close()
            return redirect("/login")
        except:
            return render_template("register.html", error="Username already exists")

    return render_template("register.html")


# ----------------- LOGIN -----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        conn = get_db()
        cursor = conn.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (username, password)
        )
        user = cursor.fetchone()
        conn.close()

        if user:
            session["user"] = username
            return redirect("/home")
        else:
            return render_template("login.html", error="Invalid username or password")

    return render_template("login.html")


# ----------------- LOGOUT -----------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect("/login")


# ----------------- HOME -----------------
@app.route("/home")
@login_required
def home():
    return render_template("index.html")


# ----------------- PREDICT -----------------
@app.route("/predict", methods=["POST"])
@login_required
def predict():
    data = [
        float(request.form["n"]),
        float(request.form["p"]),
        float(request.form["k"]),
        float(request.form["temperature"]),
        float(request.form["humidity"]),
        float(request.form["ph"]),
        float(request.form["rainfall"]),
    ]

    # main prediction
    crop = ml_model.predict([data])[0]

    # get top recommendations
    probabilities = ml_model.predict_proba([data])[0]
    labels = ml_model.classes_

    ranked = sorted(
        zip(probabilities, labels),
        reverse=True
    )

    top_crops = [name for _, name in ranked[:4]]

    return render_template(
        "result.html",
        crop=crop,
        top_crops=top_crops
    )


@app.route("/download_report")
@login_required
def download_report():
    crop = request.args.get("crop")

    file_path = "report.pdf"

    styles = getSampleStyleSheet()
    pdf = SimpleDocTemplate(file_path, pagesize=A4)

    content = []

    title = Paragraph("<b>Crop Recommendation Report</b>", styles["Title"])
    content.append(title)
    content.append(Spacer(1, 20))

    text = f"""
    <b>Recommended Crop:</b> {crop}<br/><br/>
    This crop is suitable based on soil nutrients, weather,
    PH level, and rainfall values you provided.<br/><br/>

    Thank you for using the Crop Recommendation System.
    """

    content.append(Paragraph(text, styles["BodyText"]))

    pdf.build(content)

    return send_file(file_path, as_attachment=True)


# ----------------- RUN -----------------
if __name__ == "__main__":
    app.run(debug=True)

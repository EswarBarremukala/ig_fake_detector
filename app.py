from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import json, os, hashlib
from datetime import datetime
from detector import analyze_account

app = Flask(__name__)
app.secret_key = "ig_fake_detector_secret_2024"
USERS_FILE = "users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE) as f:
        return json.load(f)

def save_users(u):
    with open(USERS_FILE, "w") as f:
        json.dump(u, f, indent=2)

def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()

@app.route("/")
def index():
    return redirect(url_for("dashboard") if "user" in session else url_for("login"))

@app.route("/login", methods=["GET","POST"])
def login():
    error = None
    if request.method == "POST":
        u, p = request.form.get("username","").strip(), request.form.get("password","")
        users = load_users()
        if u in users and users[u]["password"] == hash_pw(p):
            session["user"] = u
            return redirect(url_for("dashboard"))
        error = "Invalid username or password."
    return render_template("login.html", error=error)

@app.route("/register", methods=["GET","POST"])
def register():
    error = success = None
    if request.method == "POST":
        u  = request.form.get("username","").strip()
        p  = request.form.get("password","")
        c  = request.form.get("confirm","")
        users = load_users()
        if not u or not p:           error = "All fields are required."
        elif p != c:                 error = "Passwords do not match."
        elif len(p) < 6:             error = "Password must be at least 6 characters."
        elif u in users:             error = "Username already exists."
        else:
            users[u] = {"password": hash_pw(p), "created": str(datetime.now())}
            save_users(users)
            success = "Account created! You can now log in."
    return render_template("register.html", error=error, success=success)

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", user=session["user"])

@app.route("/analyze", methods=["POST"])
def analyze():
    if "user" not in session:
        return jsonify({"error": "Not authenticated"}), 401
    data = request.get_json()
    username = data.get("username","").strip().lstrip("@")
    if not username:
        return jsonify({"error": "Username is required"}), 400
    try:
        result = analyze_account(username)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

if __name__ == "__main__":
    app.run(debug=True, port=5000)

import os, sqlite3, secrets
import joblib
from contextlib import contextmanager
from datetime import datetime
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from flask_wtf.csrf import CSRFProtect
from PIL import Image, ImageOps

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "agri_smart.db")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

app = Flask(__name__)
app.secret_key = os.environ.get("AGRISMART_SECRET_KEY") or secrets.token_hex(32)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("AGRISMART_HTTPS_ONLY") == "1"
csrf = CSRFProtect(app)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


CROP_MODEL_PATH = os.path.join(
    BASE_DIR,
    "crop_model.pkl"
)

try:
    crop_model = joblib.load(
        CROP_MODEL_PATH
    )
except:
    crop_model = None
@contextmanager
def db():
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS farmers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            village TEXT DEFAULT '',
            phone TEXT DEFAULT '',
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS farmer_profiles (
            farmer_id TEXT PRIMARY KEY,
            location TEXT DEFAULT '',
            farm_size TEXT DEFAULT '',
            primary_crops TEXT DEFAULT '',
            language TEXT DEFAULT 'en',
            notifications INTEGER DEFAULT 1,
            voice_enabled INTEGER DEFAULT 1,
            updated_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS soil_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id TEXT NOT NULL,
            nitrogen REAL, phosphorus REAL, potassium REAL, ph REAL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS crop_recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id TEXT NOT NULL,
            crop_name TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS fertilizer_recommendations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id TEXT NOT NULL,
            crop_name TEXT NOT NULL,
            recommendation TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            farmer_id TEXT NOT NULL,
            query TEXT NOT NULL,
            response TEXT NOT NULL,
            language TEXT NOT NULL,
            category TEXT DEFAULT 'general',
            created_at TEXT NOT NULL
        )""")

def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "farmer_id" not in session:
            flash("Please log in to continue.", "warning")
            return redirect(url_for("login"))
        with db() as con:
            farmer = con.execute(
                "SELECT id FROM farmers WHERE farmer_id = ?",
                (session["farmer_id"],),
            ).fetchone()
        if farmer is None:
            session.clear()
            flash("Your login session is no longer valid. Please log in again.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def inspect_soil_image(image):
    sample = ImageOps.exif_transpose(image).convert("RGB")
    sample.thumbnail((64, 64))
    pixels = list(sample.getdata())
    brown_tones = sum(
        1 for red, green, blue in pixels
        if 35 <= red <= 190 and 20 <= green <= 150
        and red > green * 1.08 and green > blue * 1.03
    )
    share = round(brown_tones * 100 / len(pixels))
    if share >= 30:
        message = "Image mein brown/earthy tones hain; yeh soil ho sakti hai, lekin color se soil ki pushti nahi hoti."
    else:
        message = "Image mein clear brown/earthy tones kam hain; photo se soil ki pehchan nahi ho saki."
    return {"brown_tone_share": share, "message": message}

@app.route("/")
def index():
    if session.get("farmer_id"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name", "").strip()
        village = request.form.get("village", "").strip()
        phone = request.form.get("phone", "").strip()
        password = request.form.get("password", "")
        if not name or len(name) > 100 or len(village) > 100 or len(phone) > 30 or not 8 <= len(password) <= 128:
            flash("Check your name, village, and phone lengths. Passwords must contain 8 to 128 characters.", "danger")
            return render_template("register.html")
        farmer_id = "FARM" + secrets.token_hex(3).upper()
        try:
            with db() as con:
                con.execute(
                    "INSERT INTO farmers (farmer_id, name, village, phone, password_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (farmer_id, name, village, phone, generate_password_hash(password), datetime.now().isoformat(timespec="seconds"))
                )
            flash(f"Registration successful. Your Farmer ID is {farmer_id}. Save it for login.", "success")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Could not create account. Please submit again.", "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        farmer_id = request.form.get("farmer_id", "").strip().upper()
        password = request.form.get("password", "")
        if not 1 <= len(password) <= 128:
            flash("Farmer ID or password is incorrect.", "danger")
            return render_template("login.html")
        with db() as con:
            farmer = con.execute("SELECT * FROM farmers WHERE farmer_id = ?", (farmer_id,)).fetchone()
        if farmer and check_password_hash(farmer["password_hash"], password):
            session.clear()
            session["farmer_id"] = farmer["farmer_id"]
            session["farmer_name"] = farmer["name"]
            return redirect(url_for("dashboard"))
        flash("Farmer ID or password is incorrect.", "danger")
    return render_template("login.html")

@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    flash("You have logged out.", "info")
    return redirect(url_for("login"))

@app.route("/dashboard")
@login_required
def dashboard():
    with db() as con:
        farmer = con.execute("SELECT * FROM farmers WHERE farmer_id = ?", (session["farmer_id"],)).fetchone()
        soil_count = con.execute("SELECT COUNT(*) AS n FROM soil_checks WHERE farmer_id = ?", (session["farmer_id"],)).fetchone()["n"]
        crop_count = con.execute("SELECT COUNT(*) AS n FROM crop_recommendations WHERE farmer_id = ?", (session["farmer_id"],)).fetchone()["n"]
        fertilizer_count = con.execute("SELECT COUNT(*) AS n FROM fertilizer_recommendations WHERE farmer_id = ?", (session["farmer_id"],)).fetchone()["n"]
        chat_count = con.execute("SELECT COUNT(*) AS n FROM chat_history WHERE farmer_id = ?", (session["farmer_id"],)).fetchone()["n"]
    return render_template("dashboard.html", farmer=farmer, soil_count=soil_count,
                           crop_count=crop_count, fertilizer_count=fertilizer_count,
                           chat_count=chat_count, now=datetime.now().strftime("%d %b %Y"))

@app.route("/disease", methods=["GET", "POST"])
@login_required
def disease():
    result = None
    image_url = None
    selected_crop = request.form.get("crop", "Tomato").strip()
    from models.crop_disease import CROP_GUIDANCE

    if request.method == "POST":
        image = request.files.get("leaf_image")
        if selected_crop not in CROP_GUIDANCE:
            flash("Select a crop from the list.", "danger")
        elif not image or not image.filename:
            flash("Choose a leaf image first.", "warning")
        elif not allowed_file(image.filename):
            flash("Upload a JPG, JPEG, PNG, or WEBP image.", "danger")
        else:
            try:
                image.stream.seek(0)
                with Image.open(image.stream) as uploaded:
                    if uploaded.width * uploaded.height > 25_000_000:
                        raise ValueError("Image dimensions are too large. Upload an image under 25 megapixels.")
                    uploaded.verify()
                image.stream.seek(0)
                with Image.open(image.stream) as uploaded:
                    normalized = ImageOps.exif_transpose(uploaded).convert("RGB")
                    unique_name = secrets.token_hex(12) + ".jpg"
                    image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
                    normalized.save(image_path, format="JPEG", quality=90, optimize=True)
            except (OSError, ValueError, Image.DecompressionBombError):
                flash("The uploaded file is not a supported, valid image. Please choose a JPG, PNG, or WEBP leaf photo.", "danger")
            else:
                image_url = url_for("uploaded_file", filename=unique_name)
                if selected_crop != "Tomato":
                    result = {
                        "error": (
                            f"Image diagnosis is not available for {selected_crop} yet. "
                            "The local AI model was trained only on tomato images."
                        ),
                        "reference_only": True,
                    }
                else:
                    from models.crop_disease import predict_crop_disease
                    prediction = predict_crop_disease(image_path, selected_crop)
                    if prediction.get("error"):
                        result = {"error": prediction["error"]}
                    else:
                        result = {
                            "title": f"{selected_crop}: {prediction['disease']}",
                            "description": prediction["description"],
                            "confidence": prediction["confidence"],
                            "note": "AI model prediction only. Confirm with an agriculture expert before treatment.",
                        }
    return render_template(
        "disease.html",
        result=result,
        image_url=image_url,
        selected_crop=selected_crop,
        crop_guidance=CROP_GUIDANCE.get(selected_crop),
        crop_options=tuple(CROP_GUIDANCE),
    )

@app.route("/uploads/<filename>")
@login_required
def uploaded_file(filename):
    from flask import send_from_directory
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

@app.route("/weather")
@login_required
def weather():
    return render_template("weather.html")

@app.route("/soil", methods=["GET", "POST"])
@login_required
def soil():
    latest = None
    image_url = None
    image_analysis = None
    recommendations = None
    if request.method == "POST":
        image = request.files.get("soil_image")
        has_image = bool(image and image.filename)
        readings = {key: request.form.get(key, "").strip() for key in ("nitrogen", "phosphorus", "potassium", "ph")}
        has_readings = any(readings.values())
        image_path = None
        try:
            values = None
            if has_readings:
                if not all(readings.values()):
                    raise ValueError("Fill in all four soil readings, or leave them blank to use your latest saved record.")
                values = {key: float(value) for key, value in readings.items()}
                n, p, k, ph = (values[key] for key in ("nitrogen", "phosphorus", "potassium", "ph"))
                if not all(map(lambda value: value >= 0 and value < float("inf"), values.values())) or max(n, p, k) > 1000 or ph > 14:
                    raise ValueError("Enter N, P, and K from 0 to 1000, and pH from 0 to 14.")
            if not has_image and not has_readings:
                raise ValueError("Upload an image or enter all four soil readings.")
            if has_image:
                if not allowed_file(image.filename):
                    raise ValueError("Upload a JPG, JPEG, PNG, or WEBP image.")
                image.stream.seek(0)
                with Image.open(image.stream) as uploaded:
                    if uploaded.width * uploaded.height > 25_000_000:
                        raise ValueError("Image dimensions are too large. Upload an image under 25 megapixels.")
                    uploaded.verify()
                image.stream.seek(0)
                with Image.open(image.stream) as uploaded:
                    normalized = ImageOps.exif_transpose(uploaded).convert("RGB")
                    image_analysis = inspect_soil_image(normalized)
                    unique_name = secrets.token_hex(12) + ".jpg"
                    image_path = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
                    normalized.save(image_path, format="JPEG", quality=90, optimize=True)
                image_url = url_for("uploaded_file", filename=unique_name)
            with db() as con:
                if values:
                    con.execute(
                        "INSERT INTO soil_checks (farmer_id, nitrogen, phosphorus, potassium, ph, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (session["farmer_id"], n, p, k, ph, datetime.now().isoformat(timespec="seconds")),
                    )
                    flash("Soil readings saved.", "success")
                latest = con.execute(
                    "SELECT * FROM soil_checks WHERE farmer_id = ? ORDER BY id DESC LIMIT 1",
                    (session["farmer_id"],),
                ).fetchone()
            recommendation_values = values or (dict(latest) if latest else None)
            if recommendation_values:
                recommendations = get_fertilizer_recommendation(
                    recommendation_values["nitrogen"],
                    recommendation_values["phosphorus"],
                    recommendation_values["potassium"],
                    recommendation_values["ph"],
                )
            elif has_image:
                flash("Image checked. Enter soil-test readings to get nutrient recommendations.", "info")
        except (ValueError, KeyError) as error:
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
            flash(str(error) if str(error) else "Enter valid numeric readings. pH must be between 0 and 14.", "danger")
        except (OSError, Image.DecompressionBombError):
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
            flash("The uploaded file is not a supported, valid image. Choose a JPG, PNG, or WEBP image.", "danger")
        except sqlite3.Error:
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
            flash("Could not save your soil readings. Please try again.", "danger")
    with db() as con:
        if latest is None:
            latest = con.execute("SELECT * FROM soil_checks WHERE farmer_id = ? ORDER BY id DESC LIMIT 1", (session["farmer_id"],)).fetchone()
    return render_template(
        "soil.html",
        latest=latest,
        image_url=image_url,
        image_analysis=image_analysis,
        recommendations=recommendations,
    )
FERTILIZER_SCREENING_THRESHOLDS = {
    "nitrogen": 50,
    "phosphorus": 40,
    "potassium": 40,
}


def get_fertilizer_recommendation(n, p, k, ph):
    """Return cautious screening flags; these values are not fertilizer rates."""
    recommendations = []

    if n < FERTILIZER_SCREENING_THRESHOLDS["nitrogen"]:
        recommendations.append(
            "Nitrogen is below this portal's rough screening trigger (50 in the entered unit). "
            "Check the soil report unit and crop-specific advice before planning nitrogen fertilizer; "
            "this result does not calculate a urea dose."
        )

    if p < FERTILIZER_SCREENING_THRESHOLDS["phosphorus"]:
        recommendations.append(
            "Phosphorus is below this portal's rough screening trigger (40 in the entered unit). "
            "Confirm the test method and crop requirement before choosing a phosphorus source; "
            "this result does not calculate a DAP dose."
        )

    if k < FERTILIZER_SCREENING_THRESHOLDS["potassium"]:
        recommendations.append(
            "Potassium is below this portal's rough screening trigger (40 in the entered unit). "
            "Confirm the report unit and crop requirement before planning potash; "
            "this result does not calculate a dose."
        )

    if ph < 6:
        recommendations.append(
            "The entered pH is below 6. Confirm the crop's target pH and a laboratory lime requirement "
            "before considering a soil amendment; pH alone cannot determine a lime dose."
        )
    elif ph > 8:
        recommendations.append(
            "The entered pH is above 8. Ask a soil laboratory or local agriculture officer to check "
            "the cause and suitable management; compost is not a guaranteed pH correction."
        )
    elif ph == 8:
        recommendations.append(
            "The entered pH is 8.0, at the upper edge of this portal's broad screening interval. "
            "Crop suitability varies; confirm locally before choosing an amendment."
        )

    if not recommendations:
        recommendations.append(
            "No condition crossed this portal's rough screening triggers. This does not prove that "
            "the soil is balanced or that the crop needs no fertilizer."
        )

    return recommendations


def get_fertilizer_assessment(n, p, k, ph):
    readings = (
        ("Nitrogen (N)", n, FERTILIZER_SCREENING_THRESHOLDS["nitrogen"]),
        ("Phosphorus (P)", p, FERTILIZER_SCREENING_THRESHOLDS["phosphorus"]),
        ("Potassium (K)", k, FERTILIZER_SCREENING_THRESHOLDS["potassium"]),
    )
    assessment = []
    for label, value, threshold in readings:
        assessment.append({
            "label": label,
            "value": value,
            "status": "Below rough trigger" if value < threshold else "Not flagged",
            "detail": (
                f"Portal trigger: below {threshold} in the entered unit. "
                "The unit is not inferred or converted; a value not flagged here may still be unsuitable for the crop."
            ),
        })

    if ph < 6:
        ph_status = "Below broad screening interval"
        ph_detail = "Confirm crop-specific target and laboratory amendment advice."
    elif ph > 8:
        ph_status = "Above broad screening interval"
        ph_detail = "Investigate the cause with a soil lab or local agriculture officer."
    elif ph == 8:
        ph_status = "At the upper edge"
        ph_detail = "Crop suitability varies; this is not an ideal-pH verdict."
    else:
        ph_status = "No pH flag"
        ph_detail = "A crop-specific target may still be different."
    assessment.append({
        "label": "Soil pH",
        "value": ph,
        "status": ph_status,
        "detail": ph_detail,
    })
    return assessment
@app.route("/crop-recommendation", methods=["GET", "POST"])
@login_required
def crop_recommendation():

    prediction = None

    if request.method == "POST":

        try:

            n = float(request.form["nitrogen"])
            p = float(request.form["phosphorus"])
            k = float(request.form["potassium"])

            ph = float(request.form["ph"])
            temp = float(request.form["temperature"])
            humidity = float(request.form["humidity"])
            rainfall = float(request.form["rainfall"])

            if crop_model is None:
                raise RuntimeError(
                    "Crop recommendation model is missing or could not be loaded. "
                    "Place crop_model.pkl in the project folder and restart the app."
                )

            result = crop_model.predict([[
                n,
                p,
                k,
                temp,
                humidity,
                ph,
                rainfall
            ]])

            prediction = result[0]

            with db() as con:

                con.execute("""
                INSERT INTO crop_recommendations
                (
                    farmer_id,
                    crop_name,
                    created_at
                )
                VALUES (?, ?, ?)
                """,
                (
                    session["farmer_id"],
                    prediction,
                    datetime.now().isoformat(timespec="seconds")
                ))

        except Exception as e:

            flash(str(e), "danger")

    return render_template(
        "crop_recommendation.html",
        prediction=prediction
    )
@app.route("/fertilizer", methods=["GET", "POST"])
@login_required
def fertilizer():

    recommendations = None
    assessment = None
    form_values = {}

    if request.method == "POST":

        try:

            crop = request.form.get("crop", "").strip()
            form_values = {key: request.form.get(key, "").strip() for key in ("crop", "nitrogen", "phosphorus", "potassium", "ph")}
            if not crop or len(crop) > 80:
                raise ValueError("Enter a crop name up to 80 characters long.")

            n = float(form_values["nitrogen"])
            p = float(form_values["phosphorus"])
            k = float(form_values["potassium"])
            ph = float(form_values["ph"])
            if not all(map(lambda value: value >= 0 and value < float("inf"), (n, p, k, ph))) or max(n, p, k) > 1000 or ph > 14:
                raise ValueError("Enter N, P, and K from 0 to 1000, and pH from 0 to 14.")

            recommendations = get_fertilizer_recommendation(
                n, p, k, ph
            )
            assessment = get_fertilizer_assessment(n, p, k, ph)

            with db() as con:

                con.execute("""
                INSERT INTO fertilizer_recommendations
                (
                    farmer_id,
                    crop_name,
                    recommendation,
                    created_at
                )
                VALUES (?, ?, ?, ?)
                """,
                (
                    session["farmer_id"],
                    crop,
                    " | ".join(recommendations),
                    datetime.now().isoformat(timespec="seconds")
                ))

        except (ValueError, KeyError):
            flash("Enter valid numeric N, P, K and pH readings. NPK must be 0–1000 and pH 0–14.", "danger")
        except sqlite3.Error:
            flash("Could not save this recommendation. Please try again.", "danger")

    return render_template(
        "fertilizer.html",
        recommendations=recommendations,
        assessment=assessment,
        form_values=form_values
    )
@app.route("/schemes")
@login_required
def schemes():
    return render_template("schemes.html")


@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    farmer_id = session["farmer_id"]
    if request.method == "POST":
        location = request.form.get("location", "").strip()[:120]
        farm_size = request.form.get("farm_size", "").strip()[:60]
        primary_crops = request.form.get("primary_crops", "").strip()[:200]
        language = request.form.get("language", "en").strip()
        if language not in {"en", "hi"}:
            language = "en"
        notifications = 1 if request.form.get("notifications") == "1" else 0
        voice_enabled = 1 if request.form.get("voice_enabled") == "1" else 0
        with db() as con:
            con.execute(
                """INSERT INTO farmer_profiles
                   (farmer_id, location, farm_size, primary_crops, language, notifications, voice_enabled, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(farmer_id) DO UPDATE SET
                   location=excluded.location, farm_size=excluded.farm_size,
                   primary_crops=excluded.primary_crops, language=excluded.language,
                   notifications=excluded.notifications, voice_enabled=excluded.voice_enabled,
                   updated_at=excluded.updated_at""",
                (farmer_id, location, farm_size, primary_crops, language, notifications,
                 voice_enabled, datetime.now().isoformat(timespec="seconds")),
            )
        flash("Profile and preferences saved.", "success")
        return redirect(url_for("profile"))

    with db() as con:
        farmer = con.execute("SELECT * FROM farmers WHERE farmer_id = ?", (farmer_id,)).fetchone()
        profile_row = con.execute(
            "SELECT * FROM farmer_profiles WHERE farmer_id = ?", (farmer_id,)
        ).fetchone()
    return render_template("profile.html", farmer=farmer, profile=profile_row)


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    if request.method == "POST":
        language = request.form.get("language", "en").strip()
        if language not in {"en", "hi"}:
            language = "en"
        notifications = 1 if request.form.get("notifications") == "1" else 0
        voice_enabled = 1 if request.form.get("voice_enabled") == "1" else 0
        with db() as con:
            con.execute(
                """INSERT INTO farmer_profiles
                   (farmer_id, location, farm_size, primary_crops, language, notifications, voice_enabled, updated_at)
                   VALUES (?, '', '', '', ?, ?, ?, ?)
                   ON CONFLICT(farmer_id) DO UPDATE SET
                   language=excluded.language, notifications=excluded.notifications,
                   voice_enabled=excluded.voice_enabled, updated_at=excluded.updated_at""",
                (session["farmer_id"], language, notifications, voice_enabled,
                 datetime.now().isoformat(timespec="seconds")),
            )
        flash("Settings saved.", "success")
        return redirect(url_for("settings"))

    with db() as con:
        profile_row = con.execute(
            "SELECT * FROM farmer_profiles WHERE farmer_id = ?", (session["farmer_id"],)
        ).fetchone()
    return render_template("settings.html", profile=profile_row)


@app.route("/map")
@login_required
def farm_map():
    with db() as con:
        profile_row = con.execute(
            "SELECT location FROM farmer_profiles WHERE farmer_id = ?", (session["farmer_id"],)
        ).fetchone()
    return render_template("map.html", saved_location=profile_row["location"] if profile_row else "")


@app.route("/help")
@login_required
def help_page():
    return render_template("help.html")


@app.route("/about")
@login_required
def about():
    return render_template("about.html")


@app.route("/chatbot")
@login_required
def chatbot():
    with db() as con:
        rows = con.execute(
            "SELECT query, response, language, category, created_at "
            "FROM chat_history WHERE farmer_id = ? ORDER BY id DESC LIMIT 30",
            (session["farmer_id"],),
        ).fetchall()
    history = list(reversed(rows))
    return render_template("chatbot.html", history=history)


@app.route("/api/chat/ask", methods=["POST"])
@login_required
def api_chat_ask():
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    preferred_language = (payload.get("language") or "auto").strip().lower()
    if preferred_language not in {"auto", "en", "hi"}:
        preferred_language = "auto"

    if not query or len(query) > 500:
        return jsonify({"error": "Please enter a question between 1 and 500 characters."}), 400

    from models.chatbot import get_chatbot

    result = get_chatbot().ask(query, preferred_language=preferred_language)
    created_at = datetime.now().isoformat(timespec="seconds")

    with db() as con:
        con.execute(
            "INSERT INTO chat_history (farmer_id, query, response, language, category, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                session["farmer_id"],
                query,
                result["reply"],
                result["language"],
                result["category"],
                created_at,
            ),
        )

    return jsonify({**result, "created_at": created_at})


@app.route("/api/chat/clear", methods=["POST"])
@login_required
def api_chat_clear():
    with db() as con:
        con.execute("DELETE FROM chat_history WHERE farmer_id = ?", (session["farmer_id"],))
    return jsonify({"cleared": True})

@app.errorhandler(413)
def too_large(_error):
    flash("Image is too large. Maximum upload size is 8 MB.", "danger")
    return redirect(url_for("soil" if request.path == "/soil" else "disease"))

init_db()
if __name__ == "__main__":
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")

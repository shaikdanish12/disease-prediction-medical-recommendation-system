from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import re
from datetime import datetime

import joblib
import numpy as np
from sklearn.preprocessing import LabelEncoder

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
import sqlite3





app = Flask(__name__)


SYMPTOM_SYNONYMS = {
    # Fever related
    "fever"             : "high_fever",
    "temperature"       : "high_fever",
    "high fever"        : "high_fever",
    "mild fever"        : "mild_fever",
    "slight fever"      : "mild_fever",
    "low fever"         : "mild_fever",
    "burning"           : "burning_micturition",

    # Pain related
    "headache"          : "headache",
    "head pain"         : "headache",
    "head ache"         : "headache",
    "stomach pain"      : "stomach_pain",
    "stomach ache"      : "stomach_pain",
    "belly pain"        : "stomach_pain",
    "chest pain"        : "chest_pain",
    "back pain"         : "back_pain",
    "joint pain"        : "joint_pain",
    "muscle pain"       : "muscle_pain",
    "body pain"         : "muscle_pain",
    "body ache"         : "muscle_pain",
    "neck pain"         : "neck_pain",
    "knee pain"         : "knee_pain",
    "bone pain"         : "bone_pain",

    # Cold / flu
    "cold"              : "runny_nose",
    "runny nose"        : "runny_nose",
    "blocked nose"      : "congestion",
    "stuffy nose"       : "congestion",
    "sneezing"          : "continuous_sneezing",
    "sneeze"            : "continuous_sneezing",
    "cough"             : "cough",
    "dry cough"         : "cough",
    "sore throat"       : "patches_in_throat",
    "throat pain"       : "patches_in_throat",

    # Stomach / digestion
    "vomiting"          : "vomiting",
    "vomit"             : "vomiting",
    "nausea"            : "nausea",
    "diarrhea"          : "diarrhoea",
    "diarrhoea"         : "diarrhoea",
    "loose motion"      : "diarrhoea",
    "loose motions"     : "diarrhoea",
    "constipation"      : "constipation",
    "indigestion"       : "indigestion",
    "acidity"           : "acidity",
    "bloating"          : "abdominal_pain",
    "gas"               : "acidity",
    "appetite loss"     : "loss_of_appetite",
    "no appetite"       : "loss_of_appetite",
    "not eating"        : "loss_of_appetite",

    # Skin
    "rash"              : "skin_rash",
    "skin rash"         : "skin_rash",
    "itching"           : "itching",
    "itchy"             : "itching",
    "yellowish skin"    : "yellowish_skin",
    "yellow skin"       : "yellowish_skin",
    "yellow eyes"       : "yellowing_of_eyes",
    "bruising"          : "bruising",
    "blister"           : "blister",
    "pus"               : "pus_filled_pimples",
    "pimples"           : "pus_filled_pimples",

    # Energy / general
    "tired"             : "fatigue",
    "tiredness"         : "fatigue",
    "fatigue"           : "fatigue",
    "weakness"          : "weakness",
    "weak"              : "weakness",
    "dizzy"             : "dizziness",
    "dizziness"         : "dizziness",
    "fainting"          : "loss_of_balance",
    "no energy"         : "fatigue",
    "lethargy"          : "lethargy",
    "lethargic"         : "lethargy",

    # Eyes
    "red eyes"          : "redness_of_eyes",
    "watery eyes"       : "watering_from_eyes",
    "blurred vision"    : "blurred_and_distorted_vision",
    "vision problem"    : "blurred_and_distorted_vision",

    # Breathing
    "breathless"        : "breathlessness",
    "shortness of breath": "breathlessness",
    "difficulty breathing": "breathlessness",
    "wheezing"          : "breathlessness",

    # Urination
    "frequent urination": "polyuria",
    "dark urine"        : "dark_urine",
    "painful urination" : "burning_micturition",

    # Other
    "swelling"          : "swollen_legs",
    "sweating"          : "sweating",
    "chills"            : "chills",
    "anxiety"           : "anxiety",
    "depression"        : "depression",
    "weight loss"       : "weight_loss",
    "weight gain"       : "weight_gain",
    "hair loss"         : "hair_loss",
}


training_df = pd.read_csv("datasets/Training.csv")
precautions_df = pd.read_csv("datasets/precautions_cleaned.csv")
medications_df = pd.read_csv("datasets/medications.csv")
diets_df = pd.read_csv("datasets/diets.csv")
workout_df = pd.read_csv("datasets/workout_cleaned.csv")
description_df = pd.read_csv("datasets/description.csv")

medications_df.columns = medications_df.columns.str.lower()
diets_df.columns = diets_df.columns.str.lower()
workout_df.columns = workout_df.columns.str.lower()
precautions_df.columns = precautions_df.columns.str.lower()


training_df = training_df.fillna(0)

symptoms_list = [c for c in training_df.columns if c != "prognosis"]




state = "start"

user = {
    "name": "",
    "age": "",
    "gender": ""
}

last_disease = None
last_report = None





def init_db():

    conn = sqlite3.connect("patients.db")
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        age TEXT,
        gender TEXT,
        symptoms TEXT,
        disease TEXT,
        date TEXT,
        time TEXT
    )
    """)

    conn.commit()
    conn.close()


def save_patient(name, age, gender, symptoms, disease):

    now = datetime.now()

    conn = sqlite3.connect("patients.db")
    cur = conn.cursor()

    cur.execute("""
    INSERT INTO patients
    (name, age, gender, symptoms, disease, date, time)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        name,
        age,
        gender,
        symptoms,
        disease,
        now.strftime("%Y-%m-%d"),
        now.strftime("%H:%M:%S")
    ))

    conn.commit()
    conn.close()



init_db()




def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()
def format_list(items):

    result = []

    for item in items:

        item = str(item)

        # Remove brackets & quotes
        item = item.replace("[", "").replace("]", "")
        item = item.replace("'", "").replace('"', "")

        # Split by comma
        parts = item.split(",")

        for p in parts:

            p = p.strip()

            if p and p.lower() != "nan":
                result.append(p)

    return result



def is_greeting(msg):
    greetings = ["hi","hey","hai","hello","hii","heyy","hiii"]
    return any(msg.startswith(g) for g in greetings)




def extract_symptoms(sentence):
    sentence_clean = clean(sentence)
    words = sentence_clean.split()
    found = []

    # Check 1: synonym mapper (highest priority)
    for phrase, symptom in SYMPTOM_SYNONYMS.items():
        if phrase in sentence_clean:
            if symptom in symptoms_list:
                found.append(symptom)

    # Check 2: direct match against dataset symptom names
    for s in symptoms_list:
        s_readable = s.replace("_", " ").lower()
        parts = s_readable.split()

        # Full phrase match
        if s_readable in sentence_clean:
            found.append(s)
            continue

        # Partial word match
        match = sum(1 for p in parts if p in words)
        if match >= max(1, len(parts) // 2):
            found.append(s)

    return list(set(found))


def predict(sentence):

    user_sym = extract_symptoms(sentence)

    if not user_sym:
        return None, []

    best = None
    best_score = 0

    for _, row in training_df.iterrows():

        disease = row["prognosis"]
        ds = [s for s in symptoms_list if row[s] == 1]

        match = len(set(user_sym) & set(ds))

        if match == 0:
            continue

        score = (match/len(user_sym) + match/len(ds)) / 2

        if score > best_score:
            best_score = score
            best = disease

    if best_score < 0.5:
        return None, user_sym

    return best, user_sym




def normalize(text):
    return str(text).lower().strip().replace(" ", "").replace("_", "")


def get_info(df, disease, col):

    # Find disease column automatically
    disease_col = None

    for c in df.columns:
        if "disease" in c.lower() or "prognosis" in c.lower():
            disease_col = c
            break

    if disease_col is None:
        return []


    target = normalize(disease)

    df["_norm_"] = df[disease_col].apply(normalize)

    row = df[df["_norm_"] == target]

    if row.empty:
        return []

    if col not in df.columns:
        return []

    vals = row[col].astype(str).tolist()

    result = []

    for v in vals:
        if v.strip() and v.lower() != "nan":
            result.append(v.strip())

    return list(set(result))


def get_desc(d):

    row = description_df[description_df.iloc[:,0] == d]

    if row.empty:
        return "Not Available"

    return str(row.iloc[0,1])




def make_report(disease, symptoms):

    now = datetime.now()


    meds = format_list(get_info(medications_df, disease, "medication"))
    diet = format_list(get_info(diets_df, disease, "diet"))
    workout = format_list(get_info(workout_df, disease, "workout"))


    prec = []

    for col in precautions_df.columns:
        if "precaution" in col.lower():
            prec += format_list(get_info(precautions_df, disease, col))


    return f"""
=========== HEALTH REPORT ===========

Name   : {user['name']}
Age    : {user['age']}
Gender : {user['gender']}

Date   : {now.strftime('%Y-%m-%d')}
Time   : {now.strftime('%H:%M:%S')}

------------------------------------

Disease : {disease}

Symptoms:
{', '.join(symptoms)}

Description:
{get_desc(disease)}

Medicines:
- {'\n- '.join(meds) if meds else 'Not Available'}

Diet:
- {'\n- '.join(diet) if diet else 'Not Available'}

Workout:
- {'\n- '.join(workout) if workout else 'Not Available'}

Precautions:
- {'\n- '.join(set(prec)) if prec else 'Not Available'}

====================================
"""





def make_pdf(text):

    path = "health_report.pdf"

    doc = SimpleDocTemplate(path, pagesize=A4)
    styles = getSampleStyleSheet()

    elements = []

    for l in text.split("\n"):
        elements.append(Paragraph(l, styles["Normal"]))
        elements.append(Spacer(1, 8))

    doc.build(elements)

    return path




def reset():

    global state

    state = "start"

    user["name"] = ""
    user["age"] = ""
    user["gender"] = ""








def chatbot_reply(message):

    global state, last_disease, last_report

    msg = clean(message)



    if any(w in msg for w in ["thanks","thank","great","nice","good","exit"]):

        reset()

        return """
You're welcome 😊

To start a new consultation,
type Hi .
"""



    if state == "start":

        if is_greeting(msg):
            state = "name"
            return "Hello 👋 What is your name?"

        return "Hello 👋 Please type Hi to start the conversation."



    if state == "name":

        user["name"] = message.title()
        state = "age"

        return f"Nice to meet you {user['name']} 😊 \n What is your age?"



    if state == "age":

        if not msg.isdigit():
            return "Please enter age in numbers."

        user["age"] = msg
        state = "gender"

        return "What is your gender? \n (Male/Female/Other)"




    if state == "gender":

        gender = msg.lower()

        if gender not in ["male", "female", "other"]:
            return "❌ Please enter a valid gender: Male / Female / Other"

        user["gender"] = gender.title()

        state = "symptoms"

        return f"Thanks {user['name']} 😊\nPlease tell me your symptoms."


    if state == "symptoms":

        disease, symptoms = predict(message)

        if disease is None:
            return "Please explain symptoms clearly!"

        last_disease = disease
        last_report = make_report(disease, symptoms)

        save_patient(
            user["name"],
            user["age"],
            user["gender"],
            ", ".join(symptoms),
            disease
        )

        state = "options"

        return f"""
I analyzed your symptoms, {user['name']}.

Disease: {disease}

Choose an option:

1. Description
2. Medicines
3. Diet
4. Workout
5. Precaution
6. Full Report
7. Download Report
"""


    if state == "options":


        disease, symptoms = predict(message)

        if disease is not None:
            last_disease = disease
            last_report = make_report(disease, symptoms)

            state = "options"

            return f"""
    I analyzed your new symptoms, {user['name']}.

    Disease: {disease}

    Choose :

    1. Description
    2. Medicines
    3. Diet
    4. Workout
    5. Precaution
    6. Full Report
    7. Download
    """


        if msg == "1" or "description" in msg:
            return get_desc(last_disease)


        if msg == "2" or "medicine" in msg:

            meds = get_info(medications_df, last_disease, "medication")
            meds = format_list(meds)

            if not meds:
                return "Medicines: Not Available"

            return "Medicines:\n- " + "\n- ".join(meds)


        if msg == "3" or "diet" in msg:

            diet = get_info(diets_df, last_disease, "diet")
            diet = format_list(diet)

            if not diet:
                return "Diet: Not Available"

            return "Diet:\n- " + "\n- ".join(diet)


        if msg == "4" or "workout" in msg:

            workout = get_info(workout_df, last_disease, "workout")
            workout = format_list(workout)

            if not workout:
                return "Workout: Not Available"

            return "Workout:\n- " + "\n- ".join(workout)


        if msg == "5" or "precaution" in msg:

            all_p = []

            for col in precautions_df.columns:

                if "precaution" in col.lower():
                    vals = get_info(precautions_df, last_disease, col)

                    vals = format_list(vals)

                    all_p.extend(vals)

            if not all_p:
                return "Precautions: Not Available"

            return "Precautions:\n- " + "\n- ".join(set(all_p)

)

        if msg == "6" or "full" in msg:
            return last_report


        if msg == "7" or "download" in msg:
            return "__DOWNLOAD__"

        return "Please select option (1–7) or enter new symptoms."







@app.route("/")
def home():
    return render_template("index.html")

import time

@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json()
    msg = data.get("message", "")
    time.sleep(3)
    reply = chatbot_reply(msg)

    if reply == "__DOWNLOAD__":
        return jsonify({"download": True})

    return jsonify({"reply": reply})


@app.route("/download")
def download():

    if not last_report:
        return "No report"

    path = make_pdf(last_report)

    return send_file(path,
                     as_attachment=True,
                     download_name="Health_Report.pdf")






if __name__ == "__main__":
    app.run(debug=True, port=5000)

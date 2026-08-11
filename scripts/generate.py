import json, random, os, math
from pathlib import Path
from datetime import datetime, timedelta

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"

def gen_medical(n=2000):
    random.seed(42)
    symptoms = [
        "Headache", "Fever", "Cough", "Fatigue", "Chest Pain", "Shortness of Breath",
        "Nausea", "Vomiting", "Diarrhea", "Abdominal Pain", "Back Pain", "Joint Pain",
        "Dizziness", "Sore Throat", "Runny Nose", "Sneezing", "Skin Rash", "Itching",
        "Swelling", "Numbness", "Blurred Vision", "Ear Pain", "Loss of Appetite",
        "Insomnia", "Anxiety", "Depression", "Memory Problems", "Weight Loss",
        "Weight Gain", "Hair Loss"
    ]
    conditions = {
        "Headache": ["Migraine", "Tension Headache", "Cluster Headache", "Sinusitis"],
        "Fever": ["Common Cold", "Influenza", "COVID-19", "Pneumonia"],
        "Cough": ["Bronchitis", "Asthma", "Common Cold", "Allergies"],
        "Fatigue": ["Anemia", "Hypothyroidism", "Chronic Fatigue Syndrome", "Depression"],
        "Chest Pain": ["Angina", "GERD", "Pulmonary Embolism", "Anxiety"],
        "Shortness of Breath": ["Asthma", "COPD", "Heart Failure", "Pneumonia"],
        "Nausea": ["Food Poisoning", "Gastritis", "Pregnancy", "Vertigo"],
        "Abdominal Pain": ["Appendicitis", "IBS", "Gastritis", "Kidney Stones"],
        "Back Pain": ["Muscle Strain", "Herniated Disc", "Sciatica", "Arthritis"],
        "Joint Pain": ["Rheumatoid Arthritis", "Osteoarthritis", "Gout", "Lupus"],
        "Dizziness": ["Vertigo", "Hypotension", "Anemia", "Dehydration"],
        "Sore Throat": ["Pharyngitis", "Tonsillitis", "Common Cold", "Strep Throat"],
        "Skin Rash": ["Eczema", "Psoriasis", "Allergic Reaction", "Dermatitis"],
    }
    severity_levels = ["Mild", "Moderate", "Severe", "Critical"]
    severity_weights = [40, 35, 20, 5]
    urgency_levels = ["Low", "Medium", "High", "Emergency"]
    urgency_weights = [35, 35, 20, 10]
    out = []
    base_time = datetime(2024, 1, 1)
    for i in range(n):
        symptom = random.choice(symptoms)
        possible = conditions.get(symptom, ["Unknown Condition"])
        severity = random.choices(severity_levels, weights=severity_weights, k=1)[0]
        urgency = random.choices(urgency_levels, weights=urgency_weights, k=1)[0]
        num_symptoms = random.randint(1, 5)
        symptom_list = random.sample(symptoms, min(num_symptoms, len(symptoms)))
        age = max(1, min(int(random.gauss(45, 20)), 95))
        check_time = base_time + timedelta(days=random.randint(0, 365), hours=random.randint(0, 23))
        out.append({
            "id": f"sym_{i:06d}",
            "timestamp": check_time.isoformat(),
            "primary_symptom": symptom,
            "symptoms": symptom_list,
            "possible_conditions": random.sample(possible, min(2, len(possible))),
            "severity": severity,
            "urgency": urgency,
            "patient_age": age,
            "patient_gender": random.choice(["Male", "Female"]),
            "body_region": random.choice(["Head", "Chest", "Abdomen", "Back", "Limbs", "Skin", "General"]),
            "duration_days": random.randint(1, 30),
            "temperature_celsius": round(random.uniform(36.0, 40.5), 1) if "Fever" in symptom_list or random.random() < 0.2 else None,
            "recommendations": random.sample(
                ["Rest", "Hydration", "See a Doctor", "Emergency Care", "Medication", "Test Required"],
                random.randint(1, 3)
            ),
            "follow_up_needed": random.random() < 0.3,
        })
    return out

def main():
    data = gen_medical()
    DATA_DIR.mkdir(exist_ok=True)
    out = DATA_DIR / "dataset.json"
    out.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Generated {len(data)} medical symptom checker records")
    print(f"Saved to {out}")

if __name__ == "__main__":
    main()

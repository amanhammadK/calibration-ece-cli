import json, random, os, math
from pathlib import Path
from datetime import datetime, timedelta

HERE = Path(__file__).parent
DATA_DIR = HERE.parent / "data"

def gen_medical(n=2000):
    random.seed(42)
    symptom_condition_map = {
        "Headache": {"conditions": ["Migraine", "Tension Headache", "Cluster Headache", "Sinusitis"], "severity_bias": {"Mild": 0.3, "Moderate": 0.4, "Severe": 0.2, "Critical": 0.1}},
        "Fever": {"conditions": ["Common Cold", "Influenza", "COVID-19", "Pneumonia"], "severity_bias": {"Mild": 0.2, "Moderate": 0.4, "Severe": 0.3, "Critical": 0.1}},
        "Cough": {"conditions": ["Bronchitis", "Asthma", "Common Cold", "Allergies"], "severity_bias": {"Mild": 0.35, "Moderate": 0.35, "Severe": 0.2, "Critical": 0.1}},
        "Fatigue": {"conditions": ["Anemia", "Hypothyroidism", "Chronic Fatigue Syndrome", "Depression"], "severity_bias": {"Mild": 0.3, "Moderate": 0.4, "Severe": 0.2, "Critical": 0.1}},
        "Chest Pain": {"conditions": ["Angina", "GERD", "Pulmonary Embolism", "Anxiety"], "severity_bias": {"Mild": 0.1, "Moderate": 0.3, "Severe": 0.4, "Critical": 0.2}},
        "Shortness of Breath": {"conditions": ["Asthma", "COPD", "Heart Failure", "Pneumonia"], "severity_bias": {"Mild": 0.15, "Moderate": 0.35, "Severe": 0.35, "Critical": 0.15}},
        "Nausea": {"conditions": ["Food Poisoning", "Gastritis", "Pregnancy", "Vertigo"], "severity_bias": {"Mild": 0.3, "Moderate": 0.4, "Severe": 0.2, "Critical": 0.1}},
        "Abdominal Pain": {"conditions": ["Appendicitis", "IBS", "Gastritis", "Kidney Stones"], "severity_bias": {"Mild": 0.2, "Moderate": 0.35, "Severe": 0.3, "Critical": 0.15}},
        "Back Pain": {"conditions": ["Muscle Strain", "Herniated Disc", "Sciatica", "Arthritis"], "severity_bias": {"Mild": 0.3, "Moderate": 0.4, "Severe": 0.2, "Critical": 0.1}},
        "Joint Pain": {"conditions": ["Rheumatoid Arthritis", "Osteoarthritis", "Gout", "Lupus"], "severity_bias": {"Mild": 0.25, "Moderate": 0.4, "Severe": 0.25, "Critical": 0.1}},
        "Dizziness": {"conditions": ["Vertigo", "Hypotension", "Anemia", "Dehydration"], "severity_bias": {"Mild": 0.3, "Moderate": 0.4, "Severe": 0.2, "Critical": 0.1}},
        "Sore Throat": {"conditions": ["Pharyngitis", "Tonsillitis", "Common Cold", "Strep Throat"], "severity_bias": {"Mild": 0.4, "Moderate": 0.35, "Severe": 0.2, "Critical": 0.05}},
        "Skin Rash": {"conditions": ["Eczema", "Psoriasis", "Allergic Reaction", "Dermatitis"], "severity_bias": {"Mild": 0.35, "Moderate": 0.35, "Severe": 0.2, "Critical": 0.1}},
    }
    symptoms = list(symptom_condition_map.keys())
    symptom_weights = [0.12, 0.10, 0.10, 0.08, 0.08, 0.07, 0.07, 0.07, 0.06, 0.06, 0.06, 0.06, 0.07]
    severity_levels = ["Mild", "Moderate", "Severe", "Critical"]
    urgency_levels = ["Low", "Medium", "High", "Emergency"]
    urgency_from_severity = {"Mild": ["Low", "Medium"], "Moderate": ["Medium", "High"], "Severe": ["High", "Emergency"], "Critical": ["Emergency"]}
    body_region_symptom = {
        "Head": ["Headache", "Dizziness", "Sore Throat"],
        "Chest": ["Chest Pain", "Shortness of Breath", "Cough"],
        "Abdomen": ["Nausea", "Abdominal Pain"],
        "Back": ["Back Pain"],
        "Limbs": ["Joint Pain"],
        "Skin": ["Skin Rash"],
        "General": ["Fatigue", "Fever"],
    }
    region_from_symptom = {}
    for region, syms in body_region_symptom.items():
        for s in syms:
            region_from_symptom[s] = region
    seasonal_symptoms = {
        1: ["Cough", "Fever", "Sore Throat", "Fatigue"],
        2: ["Cough", "Fever", "Sore Throat"],
        3: ["Cough", "Skin Rash", "Fatigue"],
        4: ["Skin Rash", "Joint Pain"],
        5: ["Skin Rash"],
        6: ["Fatigue", "Dizziness"],
        7: ["Fatigue", "Dizziness", "Nausea"],
        8: ["Fatigue", "Nausea"],
        9: ["Cough", "Fever", "Fatigue"],
        10: ["Cough", "Fever", "Headache"],
        11: ["Cough", "Fever", "Sore Throat", "Fatigue"],
        12: ["Cough", "Fever", "Sore Throat", "Back Pain"],
    }
    out = []
    base_time = datetime(2024, 1, 1)
    for i in range(n):
        month = random.choices(range(1, 13),
            weights=[10, 9, 8, 7, 7, 6, 6, 6, 7, 8, 9, 11], k=1)[0]
        if random.random() < 0.5:
            symptom = random.choices(symptoms, weights=symptom_weights, k=1)[0]
        else:
            symptom = random.choice(seasonal_symptoms[month])
        info = symptom_condition_map[symptom]
        severity_weights = list(info["severity_bias"].values())
        severity = random.choices(severity_levels, weights=severity_weights, k=1)[0]
        urgency_pool = urgency_from_severity[severity]
        urgency = random.choice(urgency_pool)
        body_region = region_from_symptom.get(symptom, random.choice(list(body_region_symptom.keys())))
        num_symptoms = random.choices([1,2,3,4,5], weights=[25,35,20,12,8], k=1)[0]
        related = [s for s in symptoms if s != symptom and region_from_symptom.get(s) == body_region]
        extra = random.sample(related, min(num_symptoms - 1, len(related)))
        symptom_list = [symptom] + extra
        while len(symptom_list) < num_symptoms:
            extra_sym = random.choice(symptoms)
            if extra_sym not in symptom_list:
                symptom_list.append(extra_sym)
        age = max(1, min(int(random.gauss(45, 20)), 95))
        if age < 18:
            age = max(1, int(random.gauss(8, 5)))
        check_time = base_time + timedelta(days=random.randint(0, 365),
            hours=random.choices(range(24), weights=[1,1,1,1,2,3,5,7,6,5,4,4,5,6,5,4,4,5,6,5,4,3,2,1], k=1)[0])
        has_fever = "Fever" in symptom_list or random.random() < 0.15
        temp = round(random.uniform(37.5, 40.5), 1) if has_fever else (round(random.uniform(36.0, 37.2), 1) if random.random() < 0.3 else None)
        duration_base = {"Mild": 3, "Moderate": 7, "Severe": 14, "Critical": 21}[severity]
        duration = max(1, min(30, int(random.gauss(duration_base, duration_base * 0.4))))
        follow_up_rate = {"Mild": 0.15, "Moderate": 0.30, "Severe": 0.50, "Critical": 0.70}[severity]
        out.append({
            "id": f"sym_{i:06d}",
            "timestamp": check_time.isoformat(),
            "primary_symptom": symptom,
            "symptoms": symptom_list,
            "possible_conditions": random.sample(info["conditions"], min(2, len(info["conditions"]))),
            "severity": severity,
            "urgency": urgency,
            "patient_age": age,
            "patient_gender": random.choice(["Male", "Female"]),
            "body_region": body_region,
            "duration_days": duration,
            "temperature_celsius": temp,
            "recommendations": random.sample(
                ["Rest", "Hydration", "See a Doctor", "Emergency Care", "Medication", "Test Required"],
                random.randint(1, 3)
            ),
            "follow_up_needed": random.random() < follow_up_rate,
            "symptom_count": len(symptom_list),
            "age_group": "Pediatric" if age < 18 else "Adult" if age < 65 else "Geriatric",
            "season": ["Winter", "Spring", "Summer", "Fall"][(month - 1) // 3],
            "month": month,
            "has_fever": has_fever,
            "is_emergency": urgency == "Emergency",
            "condition_count": len(info["conditions"]),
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

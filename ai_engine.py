import easyocr
import re
from fuzzywuzzy import process
import hashlib
import json

# Load master drug list
with open("drug_dictionary.txt", "r") as f:
    MASTER_DRUG_LIST = [x.strip().lower() for x in f.readlines()]

# Drug interaction database (simple example)
INTERACTIONS = {
    ("warfarin", "aspirin"): "High bleeding risk",
    ("ibuprofen", "warfarin"): "Increased bleeding risk",
    ("clopidogrel", "aspirin"): "Dual antiplatelet — risk of internal bleeding",
    ("metformin", "contrast iodine"): "Lactic acidosis risk",
}

# Approved doctor public keys (blockchain will verify this too)
APPROVED_DOCTORS = {
    "0x1234abcd...": "Dr. Sharma",
    "0x9999ffff...": "Dr. Priya",
}

reader = easyocr.Reader(["en"])

def ocr_prescription(image_path):
    """Extracts raw text from image."""
    result = reader.readtext(image_path, detail=0)
    raw_text = " ".join(result)
    return raw_text.lower()

def extract_drugs(text):
    """Returns list of drugs detected using fuzzy matching."""
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    
    extracted = []
    for t in tokens:
        match, score = process.extractOne(t, MASTER_DRUG_LIST)
        if score > 88:  # threshold
            extracted.append(match)
    
    return list(set(extracted))

def check_interactions(drug_list):
    """Returns interaction warnings."""
    warnings = []
    for a in drug_list:
        for b in drug_list:
            if a == b:
                continue
            if (a, b) in INTERACTIONS:
                warnings.append(f"{a} + {b}: {INTERACTIONS[(a,b)]}")
            if (b, a) in INTERACTIONS:
                warnings.append(f"{b} + {a}: {INTERACTIONS[(b,a)]}")
    return warnings

def generate_prescription_hash(text):
    """Creates a unique fingerprint to store on blockchain."""
    return hashlib.sha256(text.encode()).hexdigest()

def verify_doctor(doctor_public_key):
    return doctor_public_key in APPROVED_DOCTORS


# Full pipeline
def process_prescription(image_path, doctor_pubkey):
    text = ocr_prescription(image_path)
    drugs = extract_drugs(text)
    interactions = check_interactions(drugs)

    # Fake doctor detection
    doctor_valid = verify_doctor(doctor_pubkey)

    # Blockchain-ready hash
    presc_hash = generate_prescription_hash(text)

    return {
        "raw_text": text,
        "drugs_detected": drugs,
        "warnings": interactions,
        "doctor_verified": doctor_valid,
        "prescription_hash": presc_hash
    }


# For quick testing
if __name__ == "__main__":
    output = process_prescription("test_prescription.jpg", "0x1234abcd...")
    print(json.dumps(output, indent=4))

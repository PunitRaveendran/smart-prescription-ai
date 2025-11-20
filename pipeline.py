# pipeline.py
import os
import re
import time
import json
import requests
from typing import List, Dict, Tuple, Any

import numpy as np
from PIL import Image
from rapidfuzz import process, fuzz

import cv2

# Transformers (TrOCR)
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
# CONFIGURATION CONSTANTS
DRUG_DICT_PATH = "drug_dictionary.txt"
TROCR_MODEL_NAME = "microsoft/trocr-base-handwritten"
RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
OCR_MAX_WIDTH = 2048
CONFIDENCE_THRESHOLD = 0.70
FUZZY_MATCH_THRESHOLD = 80
# Loading the drug dictionary
def load_drug_dictionary(path: str = DRUG_DICT_PATH) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Drug dictionary not found at {path}")
    with open(path, "r", encoding="utf8") as f:
        lines = [l.strip().lower() for l in f.readlines() if l.strip()]
    return lines

MASTER_DRUG_LIST = load_drug_dictionary()
# Loading the TrOCR model and processor
_TROCR = {"processor": None, "model": None}

def load_trocr(model_name: str = TROCR_MODEL_NAME):
    if _TROCR["processor"] is None or _TROCR["model"] is None:
        processor = TrOCRProcessor.from_pretrained(model_name)
        model = VisionEncoderDecoderModel.from_pretrained(model_name)
        model.eval()
        _TROCR["processor"] = processor
        _TROCR["model"] = model
    return _TROCR["processor"], _TROCR["model"]
# --------------------
# Image preprocessing and line detection
# --------------------
def preprocess_image(path_or_bytes) -> np.ndarray:
    """
    Accepts file path or bytes (werkzeug FileStorage.read()).
    Returns grayscale image (numpy).
    """
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imdecode(np.fromfile(path_or_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not read image input")

    h, w = img.shape[:2]
    scale = min(1.0, OCR_MAX_WIDTH / max(w, h))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        gray = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    return gray
def detect_text_lines(gray: np.ndarray) -> List[np.ndarray]:
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = 255 - thresh
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (80, 3))
    closed = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 50 or h < 10:
            continue
        boxes.append((y, x, w, h))
    boxes.sort(key=lambda b: b[0])
    lines = []
    for (y, x, w, h) in boxes:
        pad = 6
        y0 = max(0, y - pad)
        x0 = max(0, x - pad)
        y1 = min(gray.shape[0], y + h + pad)
        x1 = min(gray.shape[1], x + w + pad)
        crop = gray[y0:y1, x0:x1]
        lines.append(crop)
    if not lines:
        h = gray.shape[0]
        approx_lines = max(3, h // 120)
        row_h = h // approx_lines
        for i in range(approx_lines):
            crop = gray[i * row_h:(i + 1) * row_h, :]
            lines.append(crop)
    return lines
# --------------------
# OCR with TrOCR
def trocr_ocr_lines(line_images: List[np.ndarray], model_name: str = TROCR_MODEL_NAME) -> List[Tuple[str, float]]:
    processor, model = load_trocr(model_name)
    results = []
    for img in line_images:
        pil = Image.fromarray(img).convert("RGB")
        pixel_values = processor(images=pil, return_tensors="pt").pixel_values
        generated_ids = model.generate(pixel_values, max_length=128)
        preds = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        conf = min(0.999, 0.5 + (len(preds.split()) / 8.0))
        results.append((preds.strip(), float(conf)))
    return results
# --------------------
# Simple entity extraction
_DOSE_RE = re.compile(r'(\d+(?:\.\d+)?\s*(?:mg|g|mcg|µg|ml|units|iu))', re.IGNORECASE)
_FREQ_RE = re.compile(r'(once daily|twice daily|three times daily|every\s*\d+\s*(?:hours|hrs|h)|q\d+h|q\d+m|daily|bid|tid|qd|qhs)', re.IGNORECASE)
_DURATION_RE = re.compile(r'for\s*(\d+\s*(?:days|weeks|months))', re.IGNORECASE)

def extract_drug_entities(lines_with_conf: List[Tuple[str, float]]) -> Dict[str, Any]:
    drugs = []
    raw_lines = [t for t, c in lines_with_conf]
    for idx, (text, conf) in enumerate(lines_with_conf):
        if not text or len(text.strip()) < 2:
            continue
        candidates = re.split(r'[;,/]\s*|\s{2,}', text)
        for cand in candidates:
            cand = cand.strip()
            if len(cand) < 2:
                continue
            if re.search(r'[A-Za-z]{3,}', cand):
                dose = None
                freq = None
                duration = None
                m = _DOSE_RE.search(cand)
                if m:
                    dose = m.group(1)
                m = _FREQ_RE.search(cand)
                if m:
                    freq = m.group(1)
                m = _DURATION_RE.search(cand)
                if m:
                    duration = m.group(1)
                drugs.append({
                    "name_guess": cand,
                    "dose": dose,
                    "frequency": freq,
                    "duration": duration,
                    "line_idx": idx,
                    "line_text": text,
                    "ocr_confidence": conf
                })
    return {"drugs": drugs, "raw_lines": raw_lines}
# --------------------
# RxNorm lookup / fuzzy fallback
_RXNORM_CACHE = {}

def rxnorm_find_rxcui_by_name(drug_name: str) -> List[Dict[str, Any]]:
    key = drug_name.lower().strip()
    if key in _RXNORM_CACHE:
        return _RXNORM_CACHE[key]
    candidates = []
    try:
        url = f"{RXNAV_BASE}/rxcui.json?name={requests.utils.quote(drug_name)}"
        r = requests.get(url, timeout=4.0)
        r.raise_for_status()
        data = r.json()
        if 'idGroup' in data and 'rxnormId' in data['idGroup']:
            for rxcui in data['idGroup']['rxnormId']:
                candidates.append({"rxcui": rxcui, "name": None, "score": None})
        if not candidates:
            approx_url = f"{RXNAV_BASE}/approximateTerm.json?term={requests.utils.quote(drug_name)}"
            r2 = requests.get(approx_url, timeout=4.0)
            r2.raise_for_status()
            d2 = r2.json()
            if 'approximateGroup' in d2 and 'candidate' in d2['approximateGroup']:
                for c in d2['approximateGroup']['candidate']:
                    candidates.append({"rxcui": c.get('rxcui'), "name": c.get('name'), "score": int(c.get('score', 0))})
    except Exception:
        candidates = []
    _RXNORM_CACHE[key] = candidates
    return candidates
def normalize_drug_to_rxcui(drug_name: str, local_drug_index: List[str] = None) -> Dict[str, Any]:
    candidates = rxnorm_find_rxcui_by_name(drug_name)
    if candidates:
        best = None
        for c in candidates:
            if best is None:
                best = c
            elif (c.get("score") or 0) > (best.get("score") or 0):
                best = c
        return {
            "input": drug_name,
            "rxcui": best.get("rxcui"),
            "matched_name": best.get("name"),
            "method": "rxnav_approx" if best.get("name") else "rxnav_exact",
            "score": int(best.get("score") or 100)
        }
    if local_drug_index:
        best_name, best_score, _ = process.extractOne(drug_name, local_drug_index, scorer=fuzz.WRatio)
        if best_score >= FUZZY_MATCH_THRESHOLD:
            return {
                "input": drug_name,
                "rxcui": None,
                "matched_name": best_name,
                "method": "fuzzy_local",
                "score": int(best_score)
            }
    return {"input": drug_name, "rxcui": None, "matched_name": None, "method": "none", "score": 0}
# --------------------
# Interaction checking (pairwise via RxNav interactions)
# --------------------
def check_pairwise_interaction(rxcui1: str, rxcui2: str) -> List[Dict[str,Any]]:
    """
    Query RxNav interaction/list.json for the two rxcuis.
    Returns list of interaction dicts (may be empty)
    """
    url = f"{RXNAV_BASE}/interaction/list.json?rxcuis={rxcui1}+{rxcui2}"
    try:
        r = requests.get(url, timeout=5.0)
        r.raise_for_status()
        data = r.json()
        hits = []
        # Parse structure carefully
        try:
            groups = data.get("fullInteractionTypeGroup", [])
            for g in groups:
                fits = g.get("fullInteractionType", [])
                for fit in fits:
                    pairs = fit.get("interactionPair", [])
                    for p in pairs:
                        hits.append({
                            "description": p.get("description"),
                            "severity": p.get("severity"),
                            "interactionConcept": p.get("interactionConcept", [])
                        })
        except Exception:
            pass
        return hits
    except Exception:
        return []

def check_interactions(normalized_drugs: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    hits = []
    # Build list of rxcuis (or matched names)
    n = len(normalized_drugs)
    for i in range(n):
        for j in range(i+1, n):
            a = normalized_drugs[i]
            b = normalized_drugs[j]
            r1 = a.get("rxcui")
            r2 = b.get("rxcui")
            if r1 and r2:
                pair_hits = check_pairwise_interaction(r1, r2)
                if pair_hits:
                    hits.append({
                        "drug1": a.get("matched_name") or a.get("input"),
                        "drug2": b.get("matched_name") or b.get("input"),
                        "details": pair_hits
                    })
    return hits

# --------------------
# Full pipeline run
# --------------------
def run_pipeline_from_image_bytes(image_bytes: bytes, use_model: bool = True) -> Dict[str,Any]:
    start = time.time()
    gray = preprocess_image(image_bytes)
    lines = detect_text_lines(gray)
    if use_model:
        ocr_lines = trocr_ocr_lines(lines)
    else:
        # If model disabled (faster hack), fallback to very simple pytesseract or return raw lines as text placeholders
        ocr_lines = [( " ".join([str(i) for i in range(len(lines))]) , 0.5 )]
    entities = extract_drug_entities(ocr_lines)
    normalized = []
    for d in entities["drugs"]:
        name_guess = d["name_guess"]
        clean = re.sub(r'[^A-Za-z0-9\s\-\+(),\.]', ' ', name_guess).strip()
        norm = normalize_drug_to_rxcui(clean, local_drug_index=MASTER_DRUG_LIST)
        norm.update({
            "dose": d.get("dose"),
            "frequency": d.get("frequency"),
            "duration": d.get("duration"),
            "ocr_confidence": d.get("ocr_confidence"),
            "line_idx": d.get("line_idx"),
            "raw_line_text": d.get("line_text")
        })
        normalized.append(norm)
    interactions = check_interactions(normalized)
    if normalized:
        avg_ocr = float(np.mean([n.get("ocr_confidence", 0.5) for n in normalized]))
    else:
        avg_ocr = 0.0
    norm_coverage = sum(1 for n in normalized if n.get("matched_name") or n.get("rxcui")) / max(1, len(normalized))
    composite_confidence = avg_ocr * (0.6 + 0.4 * norm_coverage)
    needs_review = composite_confidence < CONFIDENCE_THRESHOLD or bool(interactions)
    result = {
        "lines_ocr": [{"text": t, "conf": c} for t, c in ocr_lines],
        "entities": entities,
        "normalized_drugs": normalized,
        "interactions": interactions,
        "composite_confidence": composite_confidence,
        "needs_human_review": needs_review,
        "elapsed_sec": time.time() - start
    }
    return result

def run_pipeline_from_ocr_text(ocr_text: str) -> Dict[str,Any]:
    # Useful for quick testing without images
    # Create fake lines with medium confidence
    lines = [(l.strip(), 0.8) for l in ocr_text.splitlines() if l.strip()]
    entities = extract_drug_entities(lines)
    normalized = []
    for d in entities["drugs"]:
        name_guess = d["name_guess"]
        clean = re.sub(r'[^A-Za-z0-9\s\-\+(),\.]', ' ', name_guess).strip()
        norm = normalize_drug_to_rxcui(clean, local_drug_index=MASTER_DRUG_LIST)
        norm.update({
            "dose": d.get("dose"),
            "frequency": d.get("frequency"),
            "duration": d.get("duration"),
            "ocr_confidence": d.get("ocr_confidence"),
            "line_idx": d.get("line_idx"),
            "raw_line_text": d.get("line_text")
        })
        normalized.append(norm)
    interactions = check_interactions(normalized)
    if normalized:
        avg_ocr = float(np.mean([n.get("ocr_confidence", 0.5) for n in normalized]))
    else:
        avg_ocr = 0.0
    norm_coverage = sum(1 for n in normalized if n.get("matched_name") or n.get("rxcui")) / max(1, len(normalized))
    composite_confidence = avg_ocr * (0.6 + 0.4 * norm_coverage)
    needs_review = composite_confidence < CONFIDENCE_THRESHOLD or bool(interactions)
    return {
        "lines_ocr": [{"text": t, "conf": c} for t, c in lines],
        "entities": entities,
        "normalized_drugs": normalized,
        "interactions": interactions,
        "composite_confidence": composite_confidence,
        "needs_human_review": needs_review
    }
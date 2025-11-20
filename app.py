# app.py
import os
from flask import Flask, request, jsonify
from pipeline import run_pipeline_from_image_bytes, run_pipeline_from_ocr_text

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/process-image", methods=["POST"])
def process_image():
    """
    POST form-data: file field named 'image'
    Optional param: use_model=true/false (default true)
    """
    if 'image' not in request.files:
        return jsonify({"error": "no file provided (field 'image')"}), 400
    file = request.files['image']
    data = file.read()
    use_model = request.form.get("use_model", "true").lower() != "false"
    try:
        result = run_pipeline_from_image_bytes(data, use_model=use_model)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/process-ocr-text", methods=["POST"])
def process_ocr_text():
    """
    POST JSON:
    { "ocr_text": "lines..." }
    """
    data = request.get_json()
    if not data or "ocr_text" not in data:
        return jsonify({"error": "no ocr_text provided"}), 400
    res = run_pipeline_from_ocr_text(data["ocr_text"])
    return jsonify(res)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

import os
import requests
import logging
from datetime import datetime, timedelta
from flask import Flask, request, jsonify, render_template
from openai import OpenAI

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('app.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024

# ========== Config ==========

# ========== Config ==========
TOKEN_CACHE = {
    'access_token': None,
    'expires_at': None
}

try:
    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    logger.info("DeepSeek client initialized")
except Exception as e:
    logger.error(f"DeepSeek client init failed: {e}")
    client = None

# ========== Baidu API ==========
def get_baidu_access_token():
    now = datetime.now()
    if TOKEN_CACHE['access_token'] and TOKEN_CACHE['expires_at'] and TOKEN_CACHE['expires_at'] > now:
        return TOKEN_CACHE['access_token']
    
    try:
        url = "https://aip.baidubce.com/oauth/2.0/token"
        params = {
            "grant_type": "client_credentials",
            "client_id": BAIDU_API_KEY,
            "client_secret": BAIDU_SECRET_KEY
        }
        response = requests.post(url, params=params, timeout=10)
        result = response.json()
        TOKEN_CACHE['access_token'] = result.get("access_token")
        TOKEN_CACHE['expires_at'] = now + timedelta(seconds=result.get("expires_in", 30*24*3600))
        logger.info("Baidu token obtained")
        return TOKEN_CACHE['access_token']
    except Exception as e:
        logger.error(f"Baidu token error: {e}")
        return None

def recognize_car_by_image(image_base64):
    if "," in image_base64:
        image_base64 = image_base64.split(",")[1]
    
    access_token = get_baidu_access_token()
    if not access_token:
        return {"error": "Baidu API authorization failed"}

    url = f"https://aip.baidubce.com/rest/2.0/image-classify/v1/car?access_token={access_token}"
    payload = {"image": image_base64, "top_num": 1, "baike_num": 0}
    headers = {'Content-Type': 'application/x-www-form-urlencoded'}

    try:
        response = requests.post(url, headers=headers, data=payload, timeout=20)
        result = response.json()
        if "error_code" in result:
            return {"error": f"{result['error_msg']} (code: {result['error_code']})"}
        logger.info("Car recognition success")
        return {"data": result.get("result", [])}
    except Exception as e:
        logger.error(f"Recognition failed: {e}")
        return {"error": f"Recognition failed: {str(e)}"}

# ========== AI Chat (English output) ==========
def get_ai_chat_response(message):
    if not client:
        return {"reply": "AI service is temporarily unavailable"}
    if not message.strip():
        return {"reply": "Please enter a valid question"}
    
    try:
        messages = [
            {
                "role": "system", 
                "content": """You are a professional and compliant car modification consultant. All recommendations must strictly follow local vehicle regulations and inspection rules. No illegal modifications allowed.
When recommending modification parts, always use a standard 3-column Markdown table with fixed columns: Part Name | Performance Improvement | Estimated Price
Organize content into sections, each section has its own table. Add inspection & registration notes at the end.
Keep language concise and professional. Price ranges should reflect typical market prices."""
            },
            {"role": "user", "content": message}
        ]
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=messages,
            stream=False,
            temperature=0.7,
            max_tokens=2000
        )
        return {"reply": response.choices[0].message.content.strip()}
    except Exception as e:
        logger.error(f"AI chat failed: {e}")
        return {"reply": f"Request failed: {str(e)}"}

# ========== Routes ==========
@app.route('/api/chat', methods=['POST'])
def chat_api():
    data = request.get_json()
    message = data.get("message", "").strip()
    return jsonify(get_ai_chat_response(message))

@app.route('/api/recognize_car', methods=['POST'])
def recognize_car_api():
    data = request.get_json()
    image_base64 = data.get("image_base64", "")
    return jsonify(recognize_car_by_image(image_base64))

@app.route('/api/car_modification', methods=['POST'])
def car_modification():
    data = request.get_json()
    image_base64 = data.get("image_base64", "")
    car_result = recognize_car_by_image(image_base64)
    
    if "error" in car_result:
        return jsonify(car_result)
    
    car_list = car_result.get("data", [])
    if not car_list:
        return jsonify({"error": "No vehicle detected"})
    
    car = car_list[0]
    name = car.get("name", "Unknown model")
    year = car.get("year", "Unknown year")
    score = car.get("score", 0)

    prompt = f"""Generate a compliant modification plan based on the vehicle below. No illegal modifications allowed.
Vehicle: {name}
Year: {year}
Confidence: {score:.2f}%

Output requirements:
1. Four main sections, each with a 3-column table: Part Name | Performance Improvement | Estimated Price
2. Sections:
### 1. Exterior Light Modifications (registrable)
### 2. Interior Comfort Upgrades
### 3. Chassis & Handling Optimization
### 4. Powertrain & Safety Enhancements (safety only, no aggressive power gains)
3. Final section:
### 5. Inspection & Registration Notes
List key notes in bullet points.
Use only standard Markdown tables and level-3 headings. No extra opening remarks."""

    plan = get_ai_chat_response(prompt)["reply"]
    return jsonify({
        "car_info": {"model": name, "year": year, "confidence": f"{score:.2f}%"},
        "modification_plan": plan
    })

@app.route('/')
def index():
    return render_template("index.html")

# ========== Start ==========
if __name__ == '__main__':
    host = os.getenv('FLASK_HOST', '0.0.0.0')
    port = int(os.getenv('FLASK_PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    logger.info(f"Starting server {host}:{port}")
    app.run(host=host, port=port, debug=debug, threaded=True)
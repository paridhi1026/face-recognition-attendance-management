from flask import Flask, render_template, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
from datetime import datetime
import os
import io
import re
import base64
from PIL import Image
import numpy as np
import cv2
import traceback
from deepface import DeepFace

app = Flask(__name__)
CORS(app)  # Fix CORS issues for fetch requests

known_faces_dir = r"C:\Users\Princee\OneDrive\Desktop\paridhii\face recognition project\know_faces"
attendance_file  = r"C:\Users\Princee\OneDrive\Desktop\paridhii\face recognition project\attendance.xlsx"


def recognize_face(image_pil, model_name="ArcFace"):
    try:
        # Convert PIL to numpy array
        img_array = np.array(image_pil.convert("RGB"))
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # DeepFace find returns LIST of DataFrames
        df_list = DeepFace.find(
            img_path=img_bgr,
            db_path=known_faces_dir,
            model_name=model_name,
            enforce_detection=True,
            silent=True
        )
        
        # Check if list is empty or first DataFrame is empty
        if not df_list or len(df_list) == 0:
            return None, "No matching face found in database."
        
        df = df_list[0]  # Get first DataFrame from list
        if df is None or df.empty or len(df) == 0:
            return None, "No matching face found in database."
            
        best_match_path = df.iloc[0]['identity']
        person_name = os.path.splitext(os.path.basename(best_match_path))[0]
        return person_name, None
        
    except Exception as e:
        return None, f"Recognition error: {str(e)}"


def mark_attendance(student_name):
    try:
        now = datetime.now()
        current_date = now.strftime("%Y-%m-%d")
        current_time = now.strftime("%H:%M:%S")
        
        # Read existing data
        try:
            df = pd.read_excel(attendance_file)
        except FileNotFoundError:
            df = pd.DataFrame(columns=["Name", "Date", "Time"])
        
        # Create new entry
        new_entry = pd.DataFrame({
            "Name": [student_name], 
            "Date": [current_date], 
            "Time": [current_time]
        })
        
        # Append and save
        df = pd.concat([df, new_entry], ignore_index=True)
        df.to_excel(attendance_file, index=False, engine='openpyxl')
        
        print(f"✅ Attendance marked: {student_name} at {current_date} {current_time}")
        return True
        
    except Exception as e:
        print(f"❌ Excel error: {str(e)}")
        return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    try:
        print("📥 Received upload request")
        
        # Handle file upload
        if 'file' in request.files and request.files['file'].filename:
            file = request.files['file']
            print(f"📁 Processing file upload: {file.filename}")
            img = Image.open(file.stream)
            
        # Handle webcam base64
        elif 'imageBase64' in request.form:
            data_url = request.form['imageBase64']
            print("📷 Processing webcam image")
            if data_url.startswith('data:image'):
                img_str = re.search(r'base64,(.*)', data_url).group(1)
                img_bytes = base64.b64decode(img_str)
                img = Image.open(io.BytesIO(img_bytes))
            else:
                return jsonify({"success": False, "message": "Invalid image format"}), 400
        
        else:
            return jsonify({"success": False, "message": "No image provided"}), 400
        
        # Recognize face
        print("🔍 Starting face recognition...")
        person_name, error = recognize_face(img)
        
        if error:
            print(f"❌ Recognition failed: {error}")
            return jsonify({"success": False, "message": error}), 400
        
        # Mark attendance
        print(f"✍️ Marking attendance for: {person_name}")
        if mark_attendance(person_name):
            return jsonify({
                "success": True, 
                "name": person_name, 
                "message": f"✅ Attendance marked for {person_name}!"
            })
        else:
            return jsonify({"success": False, "message": "Failed to save attendance"}), 500
            
    except Exception as e:
        print(f"💥 Upload error: {str(e)}")
        print(traceback.format_exc())
        return jsonify({"success": False, "message": f"Server error: {str(e)}"}), 500

if __name__ == '__main__':
    # Create attendance file if missing
    if not os.path.exists(attendance_file):
        pd.DataFrame(columns=["Name", "Date", "Time"]).to_excel(attendance_file, index=False)
    print("🚀 Server starting at http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

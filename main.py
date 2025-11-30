import cv2
import pandas as pd
from datetime import datetime
import os
from deepface import DeepFace

# Folder that contains reference face images (your "database")

known_faces_dir = r"C:\Users\Princee\OneDrive\Desktop\paridhii\face recognition project\know_faces"

# Function to capture image from webcam
def capture_image():
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Cannot open camera")
        return None

    frame = None
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to grab frame")
            break

        cv2.imshow("Press Space to capture, ESC to exit", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC to cancel
            frame = None
            break
        if key == 32:  # Space to capture
            break

    cam.release()
    cv2.destroyAllWindows()
    return frame

# Function to recognize face with DeepFace
def recognize_face(captured_image):
    if captured_image is None:
        return None

    # DeepFace uses BGR (OpenCV) fine; you can pass the numpy array directly
    try:
        # search in your known_faces_dir, returns a pandas DataFrame
        df = DeepFace.find(
            img_path = captured_image,
            db_path = known_faces_dir,
            model_name = "VGG-Face",   # or "Facenet", "ArcFace", etc.
            enforce_detection = True   # raise error if no face found
        )
    except Exception as e:
        print("DeepFace error:", e)
        return None

    # If no face found or no match in DB
    if df is None or len(df) == 0 or len(df[0]) == 0:
        print("No matching face found in database.")
        return None

    # Best match is first row
    best_match_path = df[0].iloc[0]["identity"]
    # Extract person name from file name (e.g. "Sagar" from ".../Sagar.jpg")
    name = os.path.splitext(os.path.basename(best_match_path))[0]
    return name

# Function to mark attendance in Excel
def mark_attendance(student_name, file="attendance.xlsx"):
    now = datetime.now()
    current_date = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M:%S")

    try:
        df = pd.read_excel(file)
    except FileNotFoundError:
        df = pd.DataFrame(columns=["Name", "Date", "Time"])

    new_record_df = pd.DataFrame(
        {"Name": [student_name], "Date": [current_date], "Time": [current_time]}
    )
    df = pd.concat([df, new_record_df], ignore_index=True)
    df.to_excel(file, index=False)
    print(f"Attendance marked for {student_name} at {current_date} {current_time}")

# Main execution
def main():
    image = capture_image()
    if image is None:
        print("No image captured.")
        return

    student_name = recognize_face(image)
    if student_name is None:
        print("Student not recognized!")
        return

    mark_attendance(student_name)

if __name__ == "__main__":
    main()

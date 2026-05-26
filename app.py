import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, Response

app = Flask(__name__)

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
# Lowering detection confidence slightly to help in low light
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# --- EXERCISE STATE VARIABLES ---
counter = 0 
stage = None  
feedback = "Waiting for detection..."
line_color = (0, 0, 255) 

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

def generate_frames():
    global counter, stage, feedback, line_color
    cap = cv2.VideoCapture(0)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
        
        # Flip the frame horizontally for a "mirror" view
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image)
        
        if results.pose_landmarks:
            landmarks = results.pose_landmarks.landmark
            
            # Check which side is more visible
            r_vis = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].visibility
            l_vis = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].visibility
            
            # Use Right side if it's more visible, otherwise Left
            if r_vis > l_vis:
                hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
                knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
                ankle = landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value]
            else:
                hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
                knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
                ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]

            # Threshold lowered to 0.5 for better detection in darker rooms
            if hip.visibility > 0.5 and knee.visibility > 0.5 and ankle.visibility > 0.5:
                hip_pos = (int(hip.x * w), int(hip.y * h))
                knee_pos = (int(knee.x * w), int(knee.y * h))
                ankle_pos = (int(ankle.x * w), int(ankle.y * h))

                angle = calculate_angle([hip.x, hip.y], [knee.x, knee.y], [ankle.x, ankle.y])
                
                # --- SQUAT LOGIC ---
                if angle > 160:
                    stage = "up"
                    line_color = (0, 0, 255) # Red (Standby)
                    feedback = "Go Down!"
                
                if angle < 110 and stage == 'up': # Adjusted to 110 for easier triggering
                    stage = "down"
                    counter += 1
                    line_color = (0, 255, 0) # Green (Correct Depth)
                    feedback = "Great! Now stand up."

                if 110 < angle < 145 and stage == 'up':
                    feedback = "Go Lower!"
                    line_color = (0, 165, 255) # Orange (Warning)

                # Draw Visuals
                cv2.line(frame, hip_pos, knee_pos, line_color, 6)
                cv2.line(frame, knee_pos, ankle_pos, line_color, 6)
                cv2.circle(frame, knee_pos, 10, (255, 255, 255), -1)
                
                # UI Dashboard
                cv2.rectangle(frame, (0,0), (300, 120), (50, 50, 50), -1)
                cv2.putText(frame, f"REPS: {counter}", (10, 35), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(frame, f"ANGLE: {int(angle)}deg", (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)
                cv2.putText(frame, feedback, (10, 105), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, line_color, 2)
            else:
                feedback = "Step back: See Hip, Knee, & Ankle"
                cv2.putText(frame, feedback, (50, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    return render_template('knee.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
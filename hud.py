import cv2
import time
import queue
import threading
from ultralytics import YOLO
import numpy as np 
from filterpy.kalman import KalmanFilter


## config
DEFAULT_CAM = 0
font = cv2.FONT_HERSHEY_SIMPLEX
font_scale = 0.6
color = (0, 255, 255) 
thickness = 2
running = True
HUD_COLOR = (0, 255, 255)


## camera thread settings
frame_queue = queue.Queue(maxsize=2)
dropped_frames = 0
latest_frame = None

## ai inference || thread settings
model = YOLO("yolov8n-pose.pt")

ai_queue = queue.Queue(maxsize=1)
latest_results = None
result_lock = threading.Lock()
MAX_RES_AGE_MS = 250
ai_fps = 0
kalman_trackers = []
BOX_COLOR_AI = (255, 255, 255)
latest_tracker_boxes = []
CONFIDENCE_THRESHOLD = 0.5




# The KalmanPointTracker class implements a Kalman filter for tracking
# each joint gets a prediction and update, this is for smoothness
class KalmanPointTracker:
    def __init__(self, x, y):
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.F = np.array([[1, 0, 1, 0],
                              [0, 1, 0, 1],
                              [0, 0, 1, 0],
                              [0, 0, 0, 1]])   
        self.kf.H = np.array([[1, 0, 0, 0],
                              [0, 1, 0, 0]])   
        self.kf.P *= 1000.0
        self.kf.R = np.eye(2) * 5
        self.kf.Q = np.eye(4) * 0.01
        self.kf.x = np.array([[x], [y], [0], [0]])

    def predict(self):
        self.kf.predict()
        return self.kf.x[0, 0], self.kf.x[1, 0]

    def update(self, x, y):
        self.kf.update(np.array([[x], [y]]))
        return self.kf.x[0, 0], self.kf.x[1, 0]




## Dedicated Threads
def camera_thread():
    """
    This function continuously captures frames from a camera, checks for dropped frames, and adds frames
    to a queue for processing.
    :return: The `camera_thread` function does not explicitly return any value. It either prints an
    error message if the camera cannot be opened or runs continuously while the `running` flag is set to
    True.
    """
    global dropped_frames 
    
    
    cap = cv2.VideoCapture(DEFAULT_CAM)
    
    ## set fps to 30 fps, for some reason it was defaulting to 15 fps?
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    if not cap.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    while running:
        grab, frame = cap.read()
        
        if not grab:
            continue
        
        if frame_queue.full():
           try:
              frame_queue.get_nowait()
              dropped_frames += 1
           except queue.Empty:
               pass 
        
        try:
            frame_queue.put_nowait((time.time(), frame))
        except queue.Full:
            pass
    
    cap.release()
    
def ai_thread():
    global latest_results, ai_fps, kalman_trackers

    while running:
        try:
            ts, frame = ai_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        start = time.time()
        results = model(frame, verbose=False)
        smoothed_keypoints = []

        for res in results:
            if res.keypoints is None or len(res.keypoints.xy) == 0:
                continue

            # Handle multiple people
            for person_kpts in res.keypoints.xy.cpu().numpy():
                if not kalman_trackers or len(kalman_trackers) != len(person_kpts):
                    kalman_trackers = [KalmanPointTracker(x, y) for (x, y) in person_kpts]

                # Update trackers with new YOLO detections
                for tracker, (x, y) in zip(kalman_trackers, person_kpts):
                    tracker.update(x, y)

        # Save timestamp so we know when the AI updated
        with result_lock:
            latest_results = (ts, None)
        ai_fps = 1.0 / (time.time() - start)
        

## drawing functions      
def draw_detections(frame):
    global kalman_trackers
    now = time.time()

    # Predict forward every frame (even between YOLO inferences)
    predicted_points = []
    for tracker in kalman_trackers:
        x, y = tracker.predict()
        predicted_points.append((x, y))

    if not predicted_points:
        return

    SKELETON = [
        (5, 7), (7, 9),
        (6, 8), (8, 10),
        (5, 6),
        (11, 12),
        (5, 11), (6, 12)
    ]

    # Draw joints
    for (x, y) in predicted_points:
        cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)

    # Draw bone, lines in between each joint 
    for (a, b) in SKELETON:
        if a < len(predicted_points) and b < len(predicted_points):
            xa, ya = predicted_points[a]
            xb, yb = predicted_points[b]
            cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 0), 2)

def draw_reticle(frame):
    """Draws a simple reticle in the center of the frame."""
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    line_len = 30


    ## reticle lines
    cv2.line(frame, (cx - line_len, cy), (cx + line_len, cy), color, 2)
    cv2.line(frame, (cx, cy - line_len), (cx, cy + line_len), color, 2)




## main thread
def main():
    global running, latest_frame
    prev_time = time.time()
    last_enq_time = 0.0
    ENQ_PERIOD_S = .2 # how often we send frames to the yolo model
    


    ai_t = threading.Thread(target=ai_thread, daemon=True)
    camera_t = threading.Thread(target=camera_thread, daemon=True)
    camera_t.start()
    ai_t.start()
  
    
    frame_count = 0      
    try:  
        while True:
            try:
                timestamp, frame = frame_queue.get_nowait()
            
        ## dont proccess each frame, grab nth frame
        ## lets assume inference is taking 150ms, and we are getting 30fps (1 frame every 33ms)
        ## lets grab every fith frame, for now to test inference 
        
            
    
                latest_frame = frame.copy()
                now = time.time()
                
                if (now - last_enq_time) >= ENQ_PERIOD_S and not ai_queue.full():
                    try:
                        ai_queue.put_nowait((timestamp, frame))
                        last_enq_time = now
                    except queue.Full:
                        pass
                
                
                current_time = time.time()
                fps = 1 / (current_time - prev_time)
                prev_time = current_time
                
                
                latency_ms = (time.time() - timestamp) * 1000

            
                
                
                # Draw HUD info
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                cv2.putText(frame, f"Latency: {latency_ms:.1f} ms", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                cv2.putText(frame, f"Dropped: {dropped_frames}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                cv2.putText(frame, f"AI FPS: {ai_fps:.1f}", (10, 120), font, font_scale, HUD_COLOR, 2)

                draw_reticle(frame)
                # update_draw_trackers(frame)
                draw_detections(frame)
            

                # Show frame≠
                cv2.imshow("HUD Prototype", frame)
                if cv2.waitKey(1) == 27:  # ESC key
                    running = False
                    break
                
            except queue.Empty:
                time.sleep(.1)
                continue
            
            
    finally:
        running = False
        camera_t.join(timeout=1)
        ai_t.join(timeout=1)
        cv2.destroyAllWindows()


                

if __name__ == "__main__":
    main()

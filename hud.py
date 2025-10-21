import cv2
import time
import queue
import threading
from ultralytics import YOLO
import numpy as np 
from kalman_cpp import KalmanPointTracker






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
KP_CONF_THRESH = 0.5   # only update Kalman if keypoint conf >= 0.5
NUM_KPTS_EXPECTED = 12 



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
    global kalman_trackers, ai_fps

    while running:
        try:
            ts, frame = ai_queue.get(timeout=0.1)
        except queue.Empty:
            continue

        t0 = time.time()
        results = model(frame, verbose=False)

  
        measurements = None 

        for res in results:
            ## just skip if no keypoints 
            if res.keypoints is None or len(res.keypoints.xy) == 0:
                continue
            
            
            ## for now we are just gonna extract kp from a single peroson, grabbing kps and confidence
            xy = res.keypoints.xy[0].cpu().numpy()        
            conf = res.keypoints.conf[0].cpu().numpy()  
            
            
            if xy.shape[0] != 17:  # Make sure we have all 17 keypoints first
                 continue
            
            ## grab keypoints from body only 
            body_indices = list(range(5, 17))
            xy_body = xy[body_indices]
            conf_body = conf[body_indices]
        
                    
            # Combine x,y,confidence into array
            measurements = np.concatenate([xy_body, conf_body[:, None]], axis=1)
            break
        if measurements is not None:
            # Lock thread, if we have a person
            with result_lock:
                if not kalman_trackers or len(kalman_trackers) != NUM_KPTS_EXPECTED:
                    kalman_trackers = [KalmanPointTracker(float(x), float(y))
                                       for (x, y, c) in measurements]

                # Update each joint: only if confidence is good; otherwise just predict
                for i, (x, y, c) in enumerate(measurements):
                    if c >= KP_CONF_THRESH:
                        kalman_trackers[i].update(float(x), float(y))
                    else:
                        # burn a predict step so the filter advances but doesn’t snap to bad data
                        kalman_trackers[i].predict()

        ai_fps = 1.0 / max(1e-6, (time.time() - t0))

        

## drawing functions      


def draw_reticle(frame):
    """Draws a simple reticle in the center of the frame."""
    height, width = frame.shape[:2]
    cx, cy = width // 2, height // 2
    line_len = 30


    ## reticle lines
    cv2.line(frame, (cx - line_len, cy), (cx + line_len, cy), color, 2)
    cv2.line(frame, (cx, cy - line_len), (cx, cy + line_len), color, 2)


def draw_detections(frame):
    # Copy references under lock so we don’t race
    with result_lock:
        trackers = kalman_trackers if kalman_trackers else None

    if not trackers:
        return 

    # Predict forward every display frame (this smooths motion between YOLO updates)
    predicted_points = []
    for kf in trackers:
        px, py = kf.predict()   # advances state
        predicted_points.append((px, py))

    # Body-only skeleton 
    SKELETON = [
        (0, 1), (0, 6), (1, 7),           # shoulders and shoulder→hip lines
        (6, 7),                           # hips  
        (0, 2), (2, 4),                   # left arm
        (1, 3), (3, 5),                   # right arm
        (6, 8), (8, 10),                  # left leg
        (7, 9), (9, 11)                   # right leg
    ]
    # Draw joints
    for (x, y) in predicted_points:
        cv2.circle(frame, (int(x), int(y)), 3, (0, 255, 255), -1)

    # Draw bones
    for (a, b) in SKELETON:
        if a < len(predicted_points) and b < len(predicted_points):
            xa, ya = predicted_points[a]
            xb, yb = predicted_points[b]
            cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), (0, 255, 0), 2)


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
                cv2.putText(frame, f"Trackers: {len(kalman_trackers)}", (10, 150), font, font_scale, HUD_COLOR, 2)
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
    print(KalmanPointTracker)
    main()

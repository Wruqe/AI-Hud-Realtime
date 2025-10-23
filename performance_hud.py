import cv2
import time
import queue
import threading
from ultralytics import YOLO
import numpy as np 
from kalman_cpp import KalmanPointTracker
import psutil
import os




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
model.to('mps')
print(f"Model device: {next(model.model.parameters()).device}")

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

# Queue visualization variables
frame_age_ms = 0
ai_queue_size = 0
camera_queue_size = 0
processing_lag_ms = 0
last_ai_processing_time = 0

# Benchmarking variables
inference_times = []
avg_inference_ms = 0
inference_count = 0 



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
    global kalman_trackers, ai_fps, ai_queue_size, processing_lag_ms, last_ai_processing_time, inference_times, avg_inference_ms, inference_count

    while running:
        try:
            ts, frame = ai_queue.get()
            ai_queue_size = ai_queue.qsize()  # Update queue size
        except queue.Empty:
            continue

        t0 = time.time()
        processing_lag_ms = (t0 - ts) * 1000  # How old is this frame?
        last_ai_processing_time = t0
        
        # Start inference timing
        inference_start = time.time()
        results = model(frame, verbose=False)
        inference_end = time.time()
        
        # Calculate and store inference time
        inference_time_ms = (inference_end - inference_start) * 1000
        inference_times.append(inference_time_ms)
        inference_count += 1
        
        # Keep only last 30 measurements for rolling average
        if len(inference_times) > 30:
            inference_times.pop(0)
        
        # Calculate rolling average
        avg_inference_ms = sum(inference_times) / len(inference_times)
        
        # Uncomment to test with artificial delay
        # time.sleep(0.3)
  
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
                        # burn a predict step so the filter advances but doesn't snap to bad data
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
    # Copy references under lock so we don't race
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

def draw_queue_visualization(frame):
    """Draw real-time queue and processing visualization"""
    global frame_age_ms, ai_queue_size, camera_queue_size, processing_lag_ms, last_ai_processing_time, avg_inference_ms, inference_count
    
    height, width = frame.shape[:2]
    
    # Background for visualization
    cv2.rectangle(frame, (width - 300, 10), (width - 10, 220), (0, 0, 0), -1)
    cv2.rectangle(frame, (width - 300, 10), (width - 10, 220), (255, 255, 255), 2)
    
    # Queue sizes
    cv2.putText(frame, f"Camera Queue: {camera_queue_size}/2", (width - 290, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(frame, f"AI Queue: {ai_queue_size}/1", (width - 290, 55), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # Frame age (how old is the frame being displayed)
    cv2.putText(frame, f"Frame Age: {frame_age_ms:.0f}ms", (width - 290, 75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Processing lag (how far behind is AI)
    cv2.putText(frame, f"AI Lag: {processing_lag_ms:.0f}ms", (width - 290, 95), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    # Inference timing
    cv2.putText(frame, f"Inference: {avg_inference_ms:.0f}ms", (width - 290, 115), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(frame, f"Count: {inference_count}", (width - 290, 135), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Visual queue representation
    # Camera queue (max 2)
    for i in range(2):
        color = (0, 255, 0) if i < camera_queue_size else (50, 50, 50)
        cv2.rectangle(frame, (width - 280 + i*20, 150), (width - 270 + i*20, 170), color, -1)
    
    # AI queue (max 1) 
    color = (255, 0, 0) if ai_queue_size > 0 else (50, 50, 50)
    cv2.rectangle(frame, (width - 280, 180), (width - 260, 200), color, -1)
    
    # Processing status
    if processing_lag_ms > 100:
        cv2.putText(frame, "AI BEHIND!", (width - 290, 210), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "AI OK", (width - 290, 210), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)


## main thread
def main():
    global running, latest_frame, frame_age_ms, camera_queue_size, ai_queue_size
    process = psutil.Process(os.getpid())
    memory_mb = process.memory_info().rss / 1024 / 1024
    prev_time = time.time()
    last_enq_time = 0.0
    

    ai_t = threading.Thread(target=ai_thread, daemon=True)
    camera_t = threading.Thread(target=camera_thread, daemon=True)
    camera_t.start()
    ai_t.start()
  
    
    frame_count = 0      
    try:  
        while True:
            try:
                timestamp, frame = frame_queue.get_nowait()
            
                # Update queue sizes for visualization
                camera_queue_size = frame_queue.qsize()
                ai_queue_size = ai_queue.qsize()
                frame_age_ms = (time.time() - timestamp) * 1000
    
                latest_frame = frame.copy()
                now = time.time()
                
                if not ai_queue.full():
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
                
                # Add black outline for better visibility
                cv2.putText(frame, f"FPS: {fps:.1f}", (9, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                
                cv2.putText(frame, f"Trackers: {len(kalman_trackers)}", (9, 149), font, font_scale, (0,0,0), 3)
                cv2.putText(frame, f"Trackers: {len(kalman_trackers)}", (10, 150), font, font_scale, HUD_COLOR, 2)
                
                cv2.putText(frame, f"Latency: {latency_ms:.1f} ms", (9, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
                cv2.putText(frame, f"Latency: {latency_ms:.1f} ms", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                
                cv2.putText(frame, f"Dropped: {dropped_frames}", (9, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
                cv2.putText(frame, f"Dropped: {dropped_frames}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                
                cv2.putText(frame, f"AI FPS: {ai_fps:.1f}", (9, 119), font, font_scale, (0,0,0), 3)
                cv2.putText(frame, f"AI FPS: {ai_fps:.1f}", (10, 120), font, font_scale, HUD_COLOR, 2)
                
                cv2.putText(frame, f"RAM: {memory_mb:.1f}MB", (9, 209), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 3)
                cv2.putText(frame, f"RAM: {memory_mb:.1f}MB", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255), 2)
                draw_reticle(frame)
                draw_detections(frame)
                draw_queue_visualization(frame)
            

                # Show frame
                cv2.imshow("Performance HUD", frame)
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
    print("Performance HUD - Queue and Inference Monitoring")
    print("Press ESC to exit")
    main()


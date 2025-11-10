import cv2
import numpy as np
import time

def main():
    # RTSP stream URL
    rtsp_url = "rtsp://192.168.0.108:9079/vis"
    
    # Create VideoCapture object for RTSP stream
    cap = cv2.VideoCapture(rtsp_url)
    
    # Check if camera opened successfully
    if not cap.isOpened():
        print("Error: Could not open RTSP stream")
        return
    
    # Get stream properties (auto-detection)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Stream opened successfully!")
    print(f"Resolution: {width}x{height}")
    print(f"FPS: {fps:.2f}")
    
    # Create window
    cv2.namedWindow('Original Stream', cv2.WINDOW_NORMAL)
    cv2.namedWindow('Median Filtered', cv2.WINDOW_NORMAL)
    
    # Resize windows for better viewing
    cv2.resizeWindow('Original Stream', 800, 600)
    cv2.resizeWindow('Median Filtered', 800, 600)
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            # Read frame from stream
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            
            # Apply 3x3 median filter
            filtered_frame = cv2.medianBlur(frame, 3)
            
            # Calculate actual FPS
            frame_count += 1
            elapsed_time = time.time() - start_time
            if elapsed_time >= 1.0:
                actual_fps = frame_count / elapsed_time
                frame_count = 0
                start_time = time.time()
                
                # Display FPS on frames
                cv2.putText(frame, f"FPS: {actual_fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(filtered_frame, f"FPS: {actual_fps:.1f}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Display original and filtered frames
            cv2.imshow('Original Stream', frame)
            cv2.imshow('Median Filtered', filtered_frame)
            
            # Break loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("\nStream interrupted by user")
    except Exception as e:
        print(f"Error during stream processing: {e}")
    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("Stream closed")

if __name__ == "__main__":
    main()

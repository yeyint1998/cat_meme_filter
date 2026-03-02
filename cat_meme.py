import cv2
import mediapipe as mp
import numpy as np

normal_img = cv2.imread("normal.png", cv2.IMREAD_UNCHANGED)
smile_img = cv2.imread("smile.png", cv2.IMREAD_UNCHANGED)
tongue_img = cv2.imread("tongue.png", cv2.IMREAD_UNCHANGED)

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=1
)

detector = FaceLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

def overlay(img, sticker, x, y, w, h):
    sticker = cv2.resize(sticker, (w, h))
    y1, y2 = max(0, y), min(img.shape[0], y + h)
    x1, x2 = max(0, x), min(img.shape[1], x + w)
    sy1, sy2 = max(0, -y), h - max(0, (y + h) - img.shape[0])
    sx1, sx2 = max(0, -x), w - max(0, (x + w) - img.shape[1])
    
    if y2 <= y1 or x2 <= x1:
        return
    
    sticker_crop = sticker[sy1:sy2, sx1:sx2]
    
    if len(sticker_crop.shape) == 3 and sticker_crop.shape[2] == 4:
        alpha = sticker_crop[:, :, 3:4] / 255.0
        img[y1:y2, x1:x2] = (alpha * sticker_crop[:, :, :3] + (1 - alpha) * img[y1:y2, x1:x2]).astype(np.uint8)
    else:
        if len(sticker_crop.shape) == 3:
            img[y1:y2, x1:x2] = sticker_crop
        else:
            img[y1:y2, x1:x2] = cv2.cvtColor(sticker_crop, cv2.COLOR_GRAY2BGR)

frame_timestamp = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect_for_video(mp_image, frame_timestamp)
    frame_timestamp += 1

    if result.face_landmarks:
        lm = result.face_landmarks[0]

        upper_lip = lm[13]
        lower_lip = lm[14]
        left_mouth = lm[61]
        right_mouth = lm[291]

        mouth_height = abs(upper_lip.y - lower_lip.y)
        mouth_width = abs(right_mouth.x - left_mouth.x)

        # Get head position (top of forehead)
        forehead = lm[10]
        left_face = lm[234]
        right_face = lm[454]

        # Sticker size based on face width
        face_width = int(abs(left_face.x - right_face.x) * w)
        size = int(face_width * 1.0)  # Adjust size as needed
        
        # Position on top of head
        center_x = int((left_face.x + right_face.x) / 2 * w)
        head_top_y = int(forehead.y * h)
        
        x = center_x - size // 2
        y = head_top_y - size  # Place above the head

        if mouth_height > 0.06:
            sticker = tongue_img
        elif mouth_width > 0.08:
            sticker = smile_img
        else:
            sticker = normal_img

        overlay(frame, sticker, x, y, size, size)

    cv2.imshow("Cat Filter", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
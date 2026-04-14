import cv2
import mediapipe as mp
import random

# ---------- MediaPipe Setup (NEW API) ----------
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

# ---------- Camera ----------
cap = cv2.VideoCapture(0)

# ---------- Game Setup ----------
block_w, block_h = 40, 40
block_speed = 15

player_w, player_h = 120, 20
player_y = 430

score = 0
game_over = False

block_x = random.randint(0, 600)
block_y = 0
player_x = 250

# ---------- Game Loop ----------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    # Convert to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_image)

    # ---------- Hand Detection ----------
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        lm = hand[8]  # index fingertip

        hand_x = int(lm.x * width)

        player_x = hand_x - player_w // 2
        player_x = max(0, min(player_x, width - player_w))

    # ---------- GAME ----------
    if not game_over:
        block_y += block_speed

        if block_y > height:
            block_y = 0
            block_x = random.randint(0, width - block_w)
            score += 1

        # Player
        cv2.rectangle(frame, (player_x, player_y),
                      (player_x + player_w, player_y + player_h),
                      (255, 0, 0), -1)

        # Block
        cv2.rectangle(frame, (block_x, block_y),
                      (block_x + block_w, block_y + block_h),
                      (0, 0, 255), -1)

        # Collision
        if (block_y + block_h > player_y and
            block_x < player_x + player_w and
            block_x + block_w > player_x):

            game_over = True

    else:
        cv2.putText(frame, "GAME OVER", (180, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 4)

        cv2.putText(frame, f"Final Score: {score}", (190, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.putText(frame, "Press R to Restart", (160, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.putText(frame, f"Score: {score}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Avoid the Falling Blocks", frame)

    key = cv2.waitKey(1) & 0xFF

    if game_over and key == ord('r'):
        score = 0
        game_over = False
        block_y = 0
        block_x = random.randint(0, width - block_w)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
import cv2
import mediapipe as mp
import time
import math

from pynput.keyboard import Controller, Key
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_PATH = "pose_landmarker_full.task"

VISIBILITY_THRESHOLD = 0.63

# P-based sword positioning
UP_THRESHOLD = 0.0
DOWN_THRESHOLD = 0.6

# Swing detection
ATTACK_THRESHOLD = 0.9          # speed that starts an attack
REST_THRESHOLD = 0.4             # speed below which the wrist counts as at rest
REST_TIME = 0.50                 # seconds of rest needed before the next attack is allowed
ATTACK_LOCKOUT = 0.4             # seconds after a trigger before another attack can start

# Attack timing
ATTACK_HOLD = 0.3                # how long z stays held
ATTACK_Z_DELAY = 0.01            # direction goes down first, z is pressed this much later
ATTACK_DIR_RELEASE_DELAY = 0.08  # direction stays held this long after z is released
ATTACK_RECOVERY = 0.05           # seconds after the attack before P-position keys can press

# Character movement
MOVEMENT_THRESHOLD = 0.12

# Smoothing
SMOOTHING = 0.35

# Camera
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Set to False to silence key event logs
DEBUG_KEYS = True

WINDOW_NAME = "First Cut Motion Controller"


# =========================================================
# KEYBOARD CONTROL
# =========================================================

keyboard = Controller()

# Movement / position keys, managed by update_keys()
held_keys = set()

# Attack keys, owned by the attack logic only
attack_held = set()


def log_key(action, key, t):
    if DEBUG_KEYS:
        print(f"{t:.3f} {action:<8} {key}")


def update_keys(new_keys, now):
    """Movement and position keys only. Never touches attack-owned keys."""
    global held_keys

    new_keys = new_keys - attack_held

    for key in held_keys - new_keys:
        log_key("RELEASE", key, now)
        keyboard.release(key)

    for key in new_keys - held_keys:
        log_key("PRESS", key, now)
        keyboard.press(key)

    held_keys = new_keys.copy()


def press_attack_key(key, now):
    """Press an attack key and take ownership of it from position/movement."""
    if key in held_keys:
        log_key("TAKEOVER", key, now)
        keyboard.release(key)
        held_keys.discard(key)

    if key not in attack_held:
        log_key("ATK PRESS", key, now)
        keyboard.press(key)
        attack_held.add(key)


def release_attack_z(now):
    if 'z' in attack_held:
        log_key("ATK REL", 'z', now)
        keyboard.release('z')
        attack_held.discard('z')


def release_attack_dir(now):
    for key in list(attack_held):
        log_key("ATK REL", key, now)
        keyboard.release(key)
    attack_held.clear()


# =========================================================
# WEBCAM
# =========================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam.")

cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # keep only the newest frame, no stale backlog

print("Camera resolution:", cap.get(cv2.CAP_PROP_FRAME_WIDTH), "x", cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, 1280, 720)


# =========================================================
# MEDIAPIPE POSE LANDMARKER
# =========================================================

options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=vision.RunningMode.VIDEO,
    num_poses=1
)


# =========================================================
# FULL BODY CONNECTIONS
# =========================================================

connections = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),

    (9, 10),
    (11, 12),

    (11, 13), (13, 15),
    (15, 17), (15, 19), (15, 21),
    (17, 19),

    (12, 14), (14, 16),
    (16, 18), (16, 20), (16, 22),
    (18, 20),

    (11, 23), (12, 24), (23, 24),

    (23, 25), (25, 27),
    (27, 29), (27, 31), (29, 31),

    (24, 26), (26, 28),
    (28, 30), (28, 32), (30, 32)
]


# =========================================================
# PREVIOUS FRAME VALUES
# =========================================================

previous_time = None

previous_wrist_x = None
previous_wrist_y = None

previous_hip_x = None
previous_hip_time = None

smoothed_vx = 0.0
smoothed_vy = 0.0
smoothed_movement = 0.0

last_timestamp = 0


# =========================================================
# ATTACK STATE
# =========================================================

attack_active = False
attack_direction = "NONE"
attack_dir_key = None           # Key.up / Key.down for vertical swings, None for horizontal
attack_start_time = 0.0
attack_end_time = 0.0
attack_z_pressed = False
attack_z_release_time = None    # when z was released, so the direction can follow
recovery_end_time = 0.0

rest_since = None
can_attack = True
last_attack_time = -1.0


def reset_tracking():
    global previous_wrist_x, previous_wrist_y, previous_time
    global previous_hip_x, previous_hip_time
    global smoothed_vx, smoothed_vy, smoothed_movement

    previous_wrist_x = None
    previous_wrist_y = None
    previous_time = None

    previous_hip_x = None
    previous_hip_time = None

    smoothed_vx = 0.0
    smoothed_vy = 0.0
    smoothed_movement = 0.0


# =========================================================
# MAIN LOOP
# =========================================================

try:

    with vision.PoseLandmarker.create_from_options(options) as landmarker:

        while True:

            success, frame = cap.read()

            if not success:
                break

            frame = cv2.flip(frame, 1)

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            current_time = time.monotonic()

            timestamp_ms = int(current_time * 1000)
            timestamp_ms = max(
                timestamp_ms,
                last_timestamp + 1
            )
            last_timestamp = timestamp_ms

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # -------------------------------------------------
            # DEFAULT VALUES
            # -------------------------------------------------

            vx = 0.0
            vy = 0.0
            speed = 0.0

            p_value = None
            position = "UNKNOWN"

            movement = "STILL"
            movement_key = None

            detection_valid = False

            # -------------------------------------------------
            # LANDMARK DETECTION
            # -------------------------------------------------

            if result.pose_landmarks:

                landmarks = result.pose_landmarks[0]

                required = [11, 12, 15, 16, 23, 24]

                detection_valid = all(
                    landmarks[i].visibility >= VISIBILITY_THRESHOLD
                    for i in required
                )

                # -------------------------------------------------
                # DRAW FULL BODY SKELETON
                # -------------------------------------------------

                for start, end in connections:

                    point1 = landmarks[start]
                    point2 = landmarks[end]

                    if (
                        point1.visibility >= VISIBILITY_THRESHOLD
                        and point2.visibility >= VISIBILITY_THRESHOLD
                    ):

                        x1 = int(point1.x * frame.shape[1])
                        y1 = int(point1.y * frame.shape[0])

                        x2 = int(point2.x * frame.shape[1])
                        y2 = int(point2.y * frame.shape[0])

                        cv2.line(
                            frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2
                        )

                for landmark in landmarks:

                    if landmark.visibility < VISIBILITY_THRESHOLD:
                        continue

                    x = int(landmark.x * frame.shape[1])
                    y = int(landmark.y * frame.shape[0])

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 0, 255),
                        -1
                    )

                # -------------------------------------------------
                # PROCESS VALID LANDMARKS
                # -------------------------------------------------

                if detection_valid:

                    # =============================================
                    # 1. P VALUE: SWORD POSITION
                    # =============================================

                    wrist_y = (
                        landmarks[15].y +
                        landmarks[16].y
                    ) / 2

                    shoulder_y = (
                        landmarks[11].y +
                        landmarks[12].y
                    ) / 2

                    hip_y = (
                        landmarks[23].y +
                        landmarks[24].y
                    ) / 2

                    denominator = hip_y - shoulder_y

                    if abs(denominator) > 0.001:

                        p_value = (
                            wrist_y - shoulder_y
                        ) / denominator

                        if p_value < UP_THRESHOLD:
                            position = "UP"

                        elif p_value > DOWN_THRESHOLD:
                            position = "DOWN"

                        else:
                            position = "MIDDLE"

                    # =============================================
                    # 2. WRIST X/Y VELOCITY
                    # =============================================

                    wrist_x = (
                        landmarks[15].x +
                        landmarks[16].x
                    ) / 2

                    if previous_time is not None:

                        dt = current_time - previous_time

                        if dt > 0:

                            raw_vx = (
                                wrist_x - previous_wrist_x
                            ) / dt

                            raw_vy = (
                                wrist_y - previous_wrist_y
                            ) / dt

                            smoothed_vx = (
                                SMOOTHING * raw_vx
                                + (1 - SMOOTHING) * smoothed_vx
                            )

                            smoothed_vy = (
                                SMOOTHING * raw_vy
                                + (1 - SMOOTHING) * smoothed_vy
                            )

                            vx = smoothed_vx
                            vy = smoothed_vy

                            speed = math.sqrt(
                                vx ** 2 + vy ** 2
                            )

                    previous_wrist_x = wrist_x
                    previous_wrist_y = wrist_y
                    previous_time = current_time

                    # =============================================
                    # 3. HIP-BASED CHARACTER MOVEMENT
                    # =============================================

                    hip_x = (
                        landmarks[23].x +
                        landmarks[24].x
                    ) / 2

                    if previous_hip_x is not None:

                        dt = current_time - previous_hip_time

                        if dt > 0:

                            raw_movement = (
                                hip_x - previous_hip_x
                            ) / dt

                            smoothed_movement = (
                                SMOOTHING * raw_movement
                                + (1 - SMOOTHING) * smoothed_movement
                            )

                            if smoothed_movement < -MOVEMENT_THRESHOLD:

                                movement = "LEFT"
                                movement_key = Key.left

                            elif smoothed_movement > MOVEMENT_THRESHOLD:

                                movement = "RIGHT"
                                movement_key = Key.right

                    previous_hip_x = hip_x
                    previous_hip_time = current_time

                else:
                    reset_tracking()

            else:
                reset_tracking()

            # -------------------------------------------------
            # 4. ATTACK DETECTION
            # -------------------------------------------------

            if not detection_valid:

                # Lost the body: release everything so nothing sticks
                if attack_active or attack_z_release_time is not None:
                    release_attack_z(current_time)
                    release_attack_dir(current_time)

                attack_active = False
                attack_direction = "NONE"
                attack_dir_key = None
                attack_z_pressed = False
                attack_z_release_time = None

                rest_since = None
                can_attack = False

            else:

                # Rest gate: attacks are only allowed after the wrist is still
                if speed < REST_THRESHOLD:

                    if rest_since is None:
                        rest_since = current_time

                    elif current_time - rest_since >= REST_TIME:
                        can_attack = True

                else:
                    rest_since = None

                # End the attack by time: z goes first
                if attack_active and current_time >= attack_end_time:

                    release_attack_z(current_time)
                    attack_z_release_time = current_time

                    attack_active = False
                    attack_direction = "NONE"
                    attack_dir_key = None
                    attack_z_pressed = False

                    recovery_end_time = current_time + ATTACK_RECOVERY

                # Direction releases on its own timer, after z
                if (
                    attack_z_release_time is not None
                    and current_time >= attack_z_release_time + ATTACK_DIR_RELEASE_DELAY
                ):
                    release_attack_dir(current_time)
                    attack_z_release_time = None

                # Start a new attack
                if (
                    can_attack
                    and not attack_active
                    and speed > ATTACK_THRESHOLD
                    and current_time - last_attack_time >= ATTACK_LOCKOUT
                ):

                    if abs(vy) >= abs(vx):

                        if vy > 0:
                            attack_direction = "UP TO DOWN"
                            attack_dir_key = Key.up

                        else:
                            attack_direction = "DOWN TO UP"
                            attack_dir_key = Key.down

                    else:

                        if vx > 0:
                            attack_direction = "LEFT TO RIGHT"
                        else:
                            attack_direction = "RIGHT TO LEFT"

                        attack_dir_key = None

                    attack_active = True
                    attack_z_pressed = False
                    can_attack = False
                    last_attack_time = current_time
                    attack_start_time = current_time
                    attack_end_time = current_time + ATTACK_HOLD

                    # Press the direction immediately and take ownership of it
                    if attack_dir_key is not None:
                        press_attack_key(attack_dir_key, current_time)

                    print("\nATTACK:", attack_direction)

                # Press z after the direction has been held for ATTACK_Z_DELAY
                if (
                    attack_active
                    and not attack_z_pressed
                    and current_time - attack_start_time >= ATTACK_Z_DELAY
                ):
                    press_attack_key('z', current_time)
                    attack_z_pressed = True

            # -------------------------------------------------
            # 5. MOVEMENT AND POSITION KEYS
            # -------------------------------------------------

            desired_keys = set()

            if movement_key is not None:
                desired_keys.add(movement_key)

            # P-position keys are blocked during an attack and its recovery
            if (
                not attack_active
                and detection_valid
                and p_value is not None
                and current_time >= recovery_end_time
            ):

                if position == "UP":
                    desired_keys.add(Key.up)

                elif position == "DOWN":
                    desired_keys.add(Key.down)

            update_keys(desired_keys, current_time)

            # -------------------------------------------------
            # 6. DISPLAY
            # -------------------------------------------------

            display = [
                f"VX: {vx:+.3f}",
                f"VY: {vy:+.3f}",
                f"SPEED: {speed:.3f}",
                f"P: {p_value:.3f}" if p_value is not None else "P: --",
                f"POSITION: {position}",
                f"CHARACTER: {movement}",
                f"ATTACK: {attack_direction if attack_active else 'NONE'}"
            ]

            for i, text in enumerate(display):

                color = (
                    (0, 0, 255)
                    if attack_active and i == 6
                    else (0, 255, 0)
                )

                cv2.putText(
                    frame,
                    text,
                    (20, 35 + i * 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2
                )

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

finally:

    update_keys(set(), time.monotonic())
    release_attack_z(time.monotonic())
    release_attack_dir(time.monotonic())

    cap.release()
    cv2.destroyAllWindows()

    print("\nController stopped. All keys released.")
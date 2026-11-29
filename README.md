# First Cut — Motion-Controlled Samurai  

A motion-controlled external controller for **First Cut** (https://drasnus.itch.io/first-cut), built using computer‑vision pose tracking. The project explores controlling the game with real‑world body movements and sword motions, without modifying the original game.

## Overview  

What if you could control a samurai using your own movements?  
This project combines webcam‑based pose tracking with Python processing to translate physical movements into keyboard inputs for **First Cut**.


https://github.com/user-attachments/assets/c24c3be2-eb9a-4d99-ab4f-d338965b7452




## Tech Stack  

| Technology | Purpose |
|------------|---------|
| Python | Main application logic |
| OpenCV | Webcam input and image processing |
| MediaPipe | Real‑time body pose tracking (`pose_landmarker_full`) |
| `pynput` | Keyboard input simulation |

## Controls  

| Physical Movement | Game Action |
|-------------------|------------|
| Body movement left/right | Player movement |
| Horizontal sword swing | Horizontal attack |
| Up‑to‑down sword swing | High vertical attack |
| Down‑to‑up sword swing | Low vertical attack |
| Pose orientation | Guard positioning |
| (Additional) | Existing game actions such as dodging and shoving are also mapped to the appropriate keys |

## Swing Detection & Timing  

The controller relies on a set of calibrated thresholds that govern when an attack is recognised and how the corresponding key presses are timed.

| Constant | Value | Description |
|----------|-------|-------------|
| `ATTACK_THRESHOLD` | 0.9 | Minimum wrist speed required to start an attack. |
| `REST_THRESHOLD` | 0.4 | Wrist speed below which the wrist is considered at rest. |
| `REST_TIME` | 0.50 s | Minimum rest duration before another attack may be triggered. |
| `ATTACK_LOCKOUT` | 0.4 s | Cool‑down period after an attack trigger during which new attacks are ignored. |
| `ATTACK_HOLD` | 0.3 s | How long the “z” key (attack) stays held. |
| `ATTACK_Z_DELAY` | 0.01 s | Delay after the directional key before the “z” key is pressed. |
| `ATTACK_DIR_RELEASE_DELAY` | 0.08 s | How long the directional key remains held after “z” is released. |
| `ATTACK_RECOVERY` | 0.05 s | Pause after the attack before position keys may be pressed again. |
| `MOVEMENT_THRESHOLD` | 0.12 | Minimum wrist velocity that qualifies as player movement. |

## Credits  

- **First Cut** – Drasnus (https://drasnus.itch.io/first-cut)  
- **MediaPipe** – https://ai.google.dev/edge/mediapipe  
- **OpenCV** – https://opencv.org/  

---  

*An experimental project showcasing how body motion can be turned into game controls, inspiring others to explore computer‑vision‑driven interaction.*

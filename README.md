# KidWatch

[![tests](https://github.com/arsayem53/Kidwatch/actions/workflows/tests.yml/badge.svg)](https://github.com/arsayem53/Kidwatch/actions/workflows/tests.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A home camera for working parents that does more than record: it **watches the video feed and raises an alarm** when something is wrong. An ESP32-S3 camera streams over Wi-Fi to your laptop, where a pose model and a face model decide what is happening.

> [!WARNING]
> This is a prototype, not a safety device. It can miss things and it can raise false alarms. Never use it as a replacement for supervising a child.

## Screenshots

<img src="docs/images/alert_02_person_in_restricted_zone.png" alt="Alert for a person in the restricted zone">

<table>
<tr>
<td align="center"><img src="docs/images/alert_01_unknown_person.png" alt="Unknown person"><br><sub>Unknown person</sub></td>
<td align="center"><img src="docs/images/alert_03_Fall.png" alt="Fall"><br><sub>Fall</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/images/alert_04_Child%20climbing_reaching%20up.png" alt="Climbing / reaching up"><br><sub>Climbing / reaching up</sub></td>
<td align="center"><img src="docs/images/alert_06_Incident.png" alt="Incident list"><br><sub>Incident list</sub></td>
</tr>
</table>

<details>
<summary>More dashboard views</summary>

<table>
<tr>
<td align="center"><img src="docs/images/dashboard01.png" alt="People tab"><br><sub>People tab</sub></td>
<td align="center"><img src="docs/images/dashboard02.png" alt="Camera tab"><br><sub>Camera tab</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/images/dashboard03.png" alt="Alerts tab"><br><sub>Alerts tab</sub></td>
<td align="center"><img src="docs/images/zone.png" alt="Restricted zone"><br><sub>Restricted zone</sub></td>
</tr>
</table>

</details>

## What it does

| Feature | How it works |
| - | - |
| **Restricted zone** | Draw an area on the live video (click points). An alert fires when a child, or an unidentified person, stays inside it. Adults are ignored. |
| **Fall detection** | Uses the body's shoulder and hip points. Needs both visible, so sitting at a desk never counts. Someone must go down *and stay down* after having been upright. |
| **Unknown person** | Faces are recognised locally. Mark family members as *Adult* / *Child*; a clear, front-facing face that is neither raises an alert (only once someone is marked, so you are never a "stranger"). |
| **Climbing / reaching up** | Optional, children only, off by default. |
| **Day / night camera mode** | Real sensor change (more gain, brighter, grainier), automatic by scene brightness or manual. A badge on the video always shows the current mode. |
| **Camera controls** | Resolution up to 3 MP, compression, brightness, contrast, sharpness, low-light boost, flip / mirror - from the dashboard. |
| **Alarm outputs** | Red glow + sound + spoken warning in the dashboard, flashing LED + buzzer + OLED on the camera, optional Telegram photo. |
| **Record + replay** | Record raw clips, then replay them offline to count false alarms and tune settings with real data. |

Everything runs **on your own computer**. Nothing is sent to the cloud (Telegram is optional and off unless you add a token).

## How it is built

```text
ESP32-S3 CAM ──Wi-Fi (MJPEG)──►  camera thread  ─┬─► video thread ──► browser dashboard
  (OV3660)                         (newest frame)  ├─► pose thread  (YOLOv8-pose, rules, tracking)
                                                   ├─► face thread  (YuNet + SFace)
                                                   └─► exposure thread (auto day/night)
```

- The threads are separate on purpose: a slow AI step can never freeze the video.
- The camera reader is custom and always keeps only the **newest** frame (no growing delay).
- The pose model sleeps in an empty, still room (about 1.5 checks/s instead of 6) and wakes up on movement.
- Alerts are rules over body points plus timing (and per-person tracking), not a single-frame guess.

## Hardware

- ESP32-S3 CAM board, N16R8 (16 MB flash / 8 MB PSRAM) with an OV3660 (or OV2640) camera
- IP5306 Type-C charging module + 3.7 V LiPo battery
- Optional: RGB LED, active buzzer, SSD1306 OLED - pins in [`docs/HARDWARE.md`](docs/HARDWARE.md "docs/HARDWARE.md")
- A laptop / PC on the same 2.4 GHz Wi-Fi. A GPU is not required.

### Device connections

![wiring-diagram](docs/images/wiring-diagram.png)

| Device | Device pin | ESP32-S3 pin | Note |
| - | - | - | - |
| OV3660 camera | ribbon cable | on-board camera connector | no jumper wires |
| OLED SSD1306 | VCC | 3V3 |   |
| OLED SSD1306 | GND | GND |   |
| OLED SSD1306 | SDA | GPIO 2 | I2C, address 0x3C |
| OLED SSD1306 | SCL | GPIO 1 | I2C |
| RGB LED (common anode) | common (+) | 3V3 |   |
| RGB LED | red | GPIO 41 | through 220 ohm |
| RGB LED | green | GPIO 40 | through 220 ohm |
| RGB LED | blue | GPIO 39 | through 220 ohm |
| Active buzzer | + | GPIO 42 |   |
| Active buzzer | - | GND |   |
| IP5306 module | OUT 5V + | 5V | powers the board |
| IP5306 module | OUT - | GND |   |
| LiPo 3.7 V battery | + (red) | IP5306 battery + pad | check polarity |
| LiPo 3.7 V battery | - (black) | IP5306 battery - pad |   |
| Charger | USB-C | IP5306 USB-C port | charges the battery |

*Do not power the board by USB and the IP5306 at the same time: disconnect the module's 5V wire before uploading code.*

### Photos

<table>
<tr>
<td align="center"><img src="docs/images/hardware_01_front.png" alt="Front"><br><sub>Front</sub></td>
<td align="center"><img src="docs/images/hardware_02_back.png" alt="Back"><br><sub>Back</sub></td>
</tr>
</table>

<table>
<tr>
<td align="center"><img src="docs/images/hardware_03_state1.png" alt="State 1"><br><sub>State 1</sub></td>
<td align="center"><img src="docs/images/hardware_03_state2.png" alt="State 2"><br><sub>State 2</sub></td>
<td align="center"><img src="docs/images/hardware_03_state3.png" alt="State 3"><br><sub>State 3</sub></td>
<td align="center"><img src="docs/images/hardware_03_state4.png" alt="State 4"><br><sub>State 4</sub></td>
</tr>
</table>

## Quick start

### 1. Flash the camera

1. Install the Arduino IDE, the ESP32 board package, and the libraries *Adafruit SSD1306* + *Adafruit GFX*.
2. Open `KidWatch/KidWatch.ino`. Copy `KidWatch/secrets.example.h` to `KidWatch/secrets.h` and enter your Wi-Fi name and password.
3. Tools: **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash **16MB**, Partition **16M Flash (3MB APP/9.9MB FATFS)**, USB CDC On Boot **Enabled**.
4. Upload. The Serial Monitor (115200) prints the stream URL.

### 2. Run the app (Linux / macOS)

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
bash start.sh                 # finds the camera by itself and opens http://localhost:5000
```

Windows: `py -m venv venv`, `venv\Scripts\pip install -r requirements.txt`, `venv\Scripts\python app.py`.

Other sources: `python app.py --source 0` (webcam), `--source clip.mp4` (video file), `--source http://<camera-ip>:81/stream`.
 The face models (about 37 MB) and `yolov8n-pose.pt` download automatically on the first run.

*`ultralytics` pulls in PyTorch, which is large. To save space on a CPU-only machine run*
 *`venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` before the line above.*

### 3. First setup in the dashboard

1. **People tab:** show your face, then set yourself to *Adult* and the child to *Child*. Delete duplicates with ✕.
2. **Camera tab:** press *Recommended settings* (720p, clean day look).
3. **Draw zone**, click points around the area, click the yellow first point to finish. Tick *Remember zone* if you want to keep it.
4. **Alerts tab:** switch rules on / off and click *Enable alert sound* once.

## Tuning with real footage

1. Press **Record clip** during normal life (and a staged fall). Clips go to `clips/`.
2. `python tools/replay.py clips/clip-XXXX.avi --zone "0.55,0.2;0.98,0.2;0.98,0.98;0.55,0.98" --fall-hold 4`
3. It prints every alarm with a timestamp. Change a setting, replay again, compare.

Main knobs are in `monitor/config.py` (`POSE_IMGSZ`, `POSE_FPS`, `ZONE_HOLD`, `LYING_ANGLE`, ...). Stronger PC? `python app.py --pose-model yolov8s-pose.pt --pose-imgsz 640`.
 Optional OpenVINO speed-up: `tools/export_model.py`.

## Tests

```bash
venv/bin/pip install -r requirements-dev.txt
venv/bin/python -m pytest -q
```

The tests cover the alert rules (sitting, falling, zone, roles, unknown person) with fake body data, so no camera or model is needed.

## Troubleshooting

| Problem | Try |
| - | - |
| `No virtual environment yet` | Run the two `venv` commands above. |
| "Not found yet" for the camera | Camera powered? Same Wi-Fi? OLED shows an IP? Or run with `--source http://<ip>:81/stream`. |
| "Camera feed stalled" | Weak Wi-Fi (check dBm in the Serial Monitor) or weak power supply or low battery (charge it). |
| Camera tab says "did not answer" | Upload the latest `KidWatch.ino`. |
| `esp_camera_init` fails | Camera ribbon not seated, PSRAM not set to *OPI PSRAM*, or a different pin map (`docs/HARDWARE.md`). |
| Only one viewer works | The ESP32 streams to one client. Close other tabs / programs using `:81/stream`. |
| Upload fails: "Failed to connect" | Hold BOOT, tap RST, release BOOT, upload again. |

## Privacy and data

- `faces.json` stores **numeric face fingerprints** of the people you enrol (no photos). Keep it private and **never commit it** - it is in `.gitignore`.
- Recorded clips and incident photos can show people at home. They stay on your computer in `clips/` and `static/snaps/` (also git-ignored).
- Tell the people you enrol, and only enrol those who agree.

## Known limits

- Fall detection needs shoulders and hips in view: mount the camera high enough.
- A child lying down on purpose right after standing will look like a fall (raise *Fall wait* in the Alerts tab).
- Kids' faces change as they grow, and the same person from a very different angle can be learned twice (delete the duplicate).
- Night mode brightens the picture but cannot see in total darkness.
- The zone is a flat 2-D area in the picture, not a floor plane.

## Project layout

```
.
├── app.py                 Entry point: reads options, starts the threads and web server
├── monitor/
│   ├── config.py          Tunable settings and file locations
│   ├── state.py           Data shared between threads, saved zone and settings
│   ├── camera.py          MJPEG reader, camera discovery, day / night mode
│   ├── faces.py           Face detection, recognition and known people
│   ├── rules.py           Posture logic, tracking and alert rules
│   ├── pose.py            YOLOv8 pose model thread
│   ├── video.py           Drawing, recording, alarm, incidents, Telegram
│   └── web.py             Flask routes
├── static/index.html      Dashboard
├── KidWatch/              ESP32-S3 Arduino sketch
├── tools/                 Clip replay and OpenVINO export
├── tests/                 Unit tests for the alert rules
└── docs/                  Hardware notes and images
```

## License

[MIT](LICENSE) © 2026 AR Sayem

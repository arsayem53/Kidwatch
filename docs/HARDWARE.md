# Hardware

Board: **ESP32-S3 CAM, N16R8** (16 MB flash, 8 MB PSRAM), OV3660 camera (an OV2640 also works).
The sketch is the single source of truth for pins: `KidWatch/KidWatch.ino`.

## Camera pins (ESP32-S3-EYE / Freenove map - the one that worked on this board)
| Signal | GPIO | Signal | GPIO |
|---|---|---|---|
| XCLK | 15 | D0 (Y2) | 11 |
| SIOD (SDA) | 4 | D1 (Y3) | 9 |
| SIOC (SCL) | 5 | D2 (Y4) | 8 |
| VSYNC | 6 | D3 (Y5) | 10 |
| HREF | 7 | D4 (Y6) | 12 |
| PCLK | 13 | D5 (Y7) | 18 |
| PWDN / RESET | not used | D6 (Y8) / D7 (Y9) | 17 / 16 |

If `esp_camera_init` fails on another board, only these pins need to change.

## Alarm add-ons (optional)
| Part | GPIO |
|---|---|
| RGB LED red / green / blue (common anode) | 41 / 40 / 39 |
| Active buzzer | 42 |
| OLED SSD1306 128x64 (I2C, address 0x3C) SDA / SCL | 2 / 1 |

GPIO 35, 36, 37 are used by the octal PSRAM on N16R8 boards: do not use them.

## Power
LiPo 3.7 V -> IP5306 module -> ESP32-S3 5V and GND pins (see [Device connections](#device-connections)).

## Arduino IDE settings
Board **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash **16MB (128Mb)**,
Partition **16M Flash (3MB APP/9.9MB FATFS)**, USB CDC On Boot **Enabled**.
Libraries: *Adafruit SSD1306*, *Adafruit GFX*.

## Camera notes (OV3660)
* 3 MP sensor. Resolutions in the dashboard: 320x240 ... 2048x1536. 1280x720 is the sweet spot for Wi-Fi.
* Fixed focus. Night mode only amplifies the light that exists: brighter but grainier. For real darkness add a light.
* Power: LiPo 3.7 V through an IP5306 module (5 V out). A weak or low battery causes reboots and stalls.

## Device connections

![Wiring diagram](images/wiring-diagram.png)

| Device | Device pin | ESP32-S3 pin | Note |
|---|---|---|---|
| OV3660 camera | ribbon cable | on-board camera connector | no jumper wires |
| OLED SSD1306 | VCC | 3V3 | |
| OLED SSD1306 | GND | GND | |
| OLED SSD1306 | SDA | GPIO 2 | I2C, address 0x3C |
| OLED SSD1306 | SCL | GPIO 1 | I2C |
| RGB LED (common anode) | common (+) | 3V3 | |
| RGB LED | red | GPIO 41 | through 220 ohm |
| RGB LED | green | GPIO 40 | through 220 ohm |
| RGB LED | blue | GPIO 39 | through 220 ohm |
| Active buzzer | + | GPIO 42 | |
| Active buzzer | - | GND | |
| IP5306 module | OUT 5V + | 5V | powers the board |
| IP5306 module | OUT - | GND | |
| LiPo 3.7 V battery | + (red) | IP5306 battery + pad | check polarity |
| LiPo 3.7 V battery | - (black) | IP5306 battery - pad | |
| Charger | USB-C | IP5306 USB-C port | charges the battery |

> Do not power the board by USB and the IP5306 at the same time: disconnect the module's 5V wire before uploading code.


## Photos

| Front | Back |
|---|---|
| ![Front](images/hardware_01_front.png) | ![Back](images/hardware_02_back.png) |

| Power on | Starting | Connecting to Wi-Fi | All clear |
|---|---|---|---|
| ![Power on](images/hardware_03_state1.png) | ![Starting](images/hardware_03_state2.png) | ![Connecting to Wi-Fi](images/hardware_03_state3.png) | ![All clear](images/hardware_03_state4.png) |


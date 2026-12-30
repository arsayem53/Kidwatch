/*
  KidWatch v2 - ESP32-S3 CAM (N16R8) + OV3660
    http://<ip>:81/stream    live MJPEG   (app.py reads this)
    http://<ip>:81/capture   one photo
    http://<ip>/control      camera settings (JSON)     http://<ip>/alarm?on=1   buzzer / red LED

  Arduino IDE -> Tools:
    Board: ESP32S3 Dev Module     PSRAM: OPI PSRAM     Flash Size: 16MB (128Mb)
    Partition Scheme: 16M Flash (3MB APP/9.9MB FATFS)   USB CDC On Boot: Enabled
    Libraries: Adafruit SSD1306 + Adafruit GFX
    First time: copy secrets.example.h to secrets.h (same folder) and fill in your Wi-Fi.
*/
#include "esp_camera.h"
#include <WiFi.h>
#include <WiFiUdp.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "esp_http_server.h"

// ---------- Wi-Fi (2.4 GHz only) ----------
#if __has_include("secrets.h")
#include "secrets.h"
#else
#error "Missing secrets.h: copy secrets.example.h to secrets.h and put your Wi-Fi name and password in it."
#endif
const char* WIFI_SSID = SECRET_WIFI_SSID;
const char* WIFI_PASS = SECRET_WIFI_PASS;
// Full power gives a stronger, steadier signal (less freezing). Only lower it (e.g.
// WIFI_POWER_15dBm) if the board reboots when it starts streaming = weak power supply.
#define WIFI_TX_POWER   WIFI_POWER_19_5dBm

// ---------- camera ----------
#define DEFAULT_SIZE_INDEX 3     // 0=320x240 1=640x480 2=800x600 3=1280x720 4=1600x1200 5=1920x1080 6=2048x1536
#define JPEG_QUALITY       12    // 10 = best picture, 30 = smallest file
#define FLIP_VERTICAL      1
#define MIRROR_HORIZ       1

static const framesize_t SIZES[] = {FRAMESIZE_QVGA, FRAMESIZE_VGA, FRAMESIZE_SVGA, FRAMESIZE_HD,
                                    FRAMESIZE_UXGA, FRAMESIZE_FHD, FRAMESIZE_QXGA};
static const int N_SIZES = sizeof(SIZES) / sizeof(SIZES[0]);

// ---------- extras on the board ----------
#define RED_PIN    41
#define GREEN_PIN  40
#define BLUE_PIN   39
#define BUZZER_PIN 42
#define OLED_SDA   2
#define OLED_SCL   1
#define COMMON_ANODE 1
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
bool oledOk = false;
volatile bool alarmOn = false;
volatile unsigned long alarmSeen = 0;
bool cameraOk = false;
bool nightMode = false;
WiFiUDP beacon;

void rgb(bool r, bool g, bool b) {
  digitalWrite(RED_PIN, r != COMMON_ANODE);
  digitalWrite(GREEN_PIN, g != COMMON_ANODE);
  digitalWrite(BLUE_PIN, b != COMMON_ANODE);
}

// redraws the OLED only when the text really changed (drawing is slow on I2C)
void screen(const char* big, const char* small) {
  static String lastBig, lastSmall;
  if (!oledOk || (lastBig == big && lastSmall == small)) return;
  lastBig = big; lastSmall = small;
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);  oled.setCursor(0, 0);  oled.print("KidWatch");
  oled.setTextSize(2);  oled.setCursor(0, 22); oled.print(big);
  oled.setTextSize(1);  oled.setCursor(0, 52); oled.print(small);
  oled.display();
}

// ---------- sensor presets ----------
#define SET(fn, v) do { if (s->fn) s->fn(s, (v)); } while (0)

static void setGain(sensor_t *s, int g) {
  if (s->set_gainceiling) s->set_gainceiling(s, (gainceiling_t)constrain(g, 0, 6));
}

// Day:   low gain ceiling = clean, low-noise picture.
// Night: allows much more amplification and slower exposure = brighter, but grainier.
static void applyMode(sensor_t *s, bool night) {
  nightMode = night;
  SET(set_exposure_ctrl, 1);
  SET(set_gain_ctrl, 1);
  SET(set_whitebal, 1);
  SET(set_lenc, 1);                    // fixes dark corners
  SET(set_bpc, 1);
  SET(set_wpc, 1);
  SET(set_brightness, 1);              // OV3660 is dark by default
  SET(set_saturation, -1);
  if (night) {
    SET(set_aec2, 1);
    setGain(s, 5);                     // 64x
    SET(set_ae_level, 1);
    SET(set_contrast, 1);
  } else {
    SET(set_aec2, 0);
    setGain(s, 2);                     // 8x
    SET(set_ae_level, 0);
    SET(set_contrast, 0);
  }
}

static int sizeIndex(framesize_t f) {
  for (int i = 0; i < N_SIZES; i++) if (SIZES[i] == f) return i;
  return 1;
}

// ---------- HTTP handlers ----------
static esp_err_t index_handler(httpd_req_t *req) {
  const char* html =
    "<html><body style='font-family:sans-serif'><h3>KidWatch camera</h3>"
    "<p><a href='/stream'>/stream</a> &nbsp; <a href='/capture'>/capture</a></p>"
    "<p>Only ONE viewer can use /stream at a time.</p></body></html>";
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t capture_handler(httpd_req_t *req) {
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) { httpd_resp_send_500(req); return ESP_FAIL; }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  esp_err_t res = httpd_resp_send(req, (const char*)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  return res;
}

static esp_err_t stream_handler(httpd_req_t *req) {
  static const char* BOUNDARY = "\r\n--frame\r\n";
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  char part[64];
  int failures = 0;
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      if (++failures > 20) return ESP_FAIL;
      delay(20);
      continue;
    }
    failures = 0;
    size_t hlen = snprintf(part, sizeof(part),
                           "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", (unsigned)fb->len);
    esp_err_t res = httpd_resp_send_chunk(req, BOUNDARY, strlen(BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
  }
  return ESP_OK;
}

// GET /control                    -> current settings as JSON
// GET /control?var=NAME&val=N     -> change one setting, then return the JSON
static esp_err_t control_handler(httpd_req_t *req) {
  sensor_t *s = esp_camera_sensor_get();
  char q[96], var[16], val[8];
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK &&
      httpd_query_key_value(q, "var", var, sizeof(var)) == ESP_OK &&
      httpd_query_key_value(q, "val", val, sizeof(val)) == ESP_OK) {
    int v = atoi(val);
    if      (!strcmp(var, "size") && psramFound()) SET(set_framesize, SIZES[constrain(v, 0, N_SIZES - 1)]);
    else if (!strcmp(var, "quality"))     SET(set_quality, constrain(v, 10, 30));
    else if (!strcmp(var, "brightness"))  SET(set_brightness, constrain(v, -2, 2));
    else if (!strcmp(var, "contrast"))    SET(set_contrast, constrain(v, -2, 2));
    else if (!strcmp(var, "saturation"))  SET(set_saturation, constrain(v, -2, 2));
    else if (!strcmp(var, "sharpness"))   SET(set_sharpness, constrain(v, -2, 2));
    else if (!strcmp(var, "gainceiling")) setGain(s, v);
    else if (!strcmp(var, "ae_level"))    SET(set_ae_level, constrain(v, -2, 2));
    else if (!strcmp(var, "lenc"))        SET(set_lenc, v != 0);
    else if (!strcmp(var, "flip"))        SET(set_vflip, v != 0);
    else if (!strcmp(var, "mirror"))      SET(set_hmirror, v != 0);
    else if (!strcmp(var, "night"))       applyMode(s, v != 0);
    else if (!strcmp(var, "preset")) {    // "recommended": 720p, clean day settings, a little sharpening
      SET(set_framesize, SIZES[DEFAULT_SIZE_INDEX]);
      SET(set_quality, JPEG_QUALITY);
      SET(set_sharpness, 1);
      applyMode(s, false);
    }
  }
  char json[320];
  snprintf(json, sizeof(json),
    "{\"size\":%d,\"quality\":%d,\"brightness\":%d,\"contrast\":%d,\"saturation\":%d,\"sharpness\":%d,"
    "\"gainceiling\":%d,\"ae_level\":%d,\"lenc\":%d,\"flip\":%d,\"mirror\":%d,\"night\":%d}",
    sizeIndex(s->status.framesize), (int)s->status.quality, (int)s->status.brightness,
    (int)s->status.contrast, (int)s->status.saturation, (int)s->status.sharpness,
    (int)s->status.gainceiling, (int)s->status.ae_level, (int)s->status.lenc,
    (int)s->status.vflip, (int)s->status.hmirror, nightMode ? 1 : 0);
  httpd_resp_set_type(req, "application/json");
  return httpd_resp_send(req, json, HTTPD_RESP_USE_STRLEN);
}

static esp_err_t alarm_handler(httpd_req_t *req) {
  char q[16];
  alarmOn = httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK && !strcmp(q, "on=1");
  alarmSeen = millis();
  return httpd_resp_send(req, "ok", 2);
}

void startServer() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 81;
  cfg.send_wait_timeout = 5;       // a slow PC gets 5 s before the camera gives up on it
  cfg.recv_wait_timeout = 5;
  cfg.lru_purge_enable = true;
  httpd_handle_t server = NULL;
  httpd_uri_t u_index   = {"/",        HTTP_GET, index_handler,   NULL};
  httpd_uri_t u_capture = {"/capture", HTTP_GET, capture_handler, NULL};
  httpd_uri_t u_stream  = {"/stream",  HTTP_GET, stream_handler,  NULL};
  if (httpd_start(&server, &cfg) == ESP_OK) {
    httpd_register_uri_handler(server, &u_index);
    httpd_register_uri_handler(server, &u_capture);
    httpd_register_uri_handler(server, &u_stream);
  }
  // second server: the stream keeps the first one busy
  httpd_config_t cfg2 = HTTPD_DEFAULT_CONFIG();
  cfg2.server_port = 80;
  cfg2.ctrl_port += 1;
  httpd_handle_t control = NULL;
  httpd_uri_t u_control = {"/control", HTTP_GET, control_handler, NULL};
  httpd_uri_t u_alarm   = {"/alarm",   HTTP_GET, alarm_handler,   NULL};
  if (httpd_start(&control, &cfg2) == ESP_OK) {
    httpd_register_uri_handler(control, &u_control);
    httpd_register_uri_handler(control, &u_alarm);
  }
}

bool startCamera() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer   = LEDC_TIMER_0;
  // ESP32-S3-EYE / Freenove pin map (tested on the board used here)
  c.pin_d0 = 11; c.pin_d1 = 9;  c.pin_d2 = 8;  c.pin_d3 = 10;
  c.pin_d4 = 12; c.pin_d5 = 18; c.pin_d6 = 17; c.pin_d7 = 16;
  c.pin_xclk = 15; c.pin_pclk = 13;
  c.pin_vsync = 6; c.pin_href = 7;
  c.pin_sccb_sda = 4; c.pin_sccb_scl = 5;
  c.pin_pwdn = -1; c.pin_reset = -1;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.jpeg_quality = JPEG_QUALITY;

  if (psramFound()) {
    c.frame_size  = FRAMESIZE_QXGA;   // buffers are sized for the BIGGEST picture; we switch down below
    c.fb_count    = 2;
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.grab_mode   = CAMERA_GRAB_LATEST;
  } else {
    Serial.println("WARNING: no PSRAM, low resolution only. Check Tools > PSRAM = OPI PSRAM.");
    c.frame_size  = FRAMESIZE_QVGA;
    c.fb_count    = 1;
    c.fb_location = CAMERA_FB_IN_DRAM;
    c.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
  }

  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("Camera init failed (0x%x)\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  if (psramFound()) SET(set_framesize, SIZES[DEFAULT_SIZE_INDEX]);
  SET(set_sharpness, 1);
  applyMode(s, false);
  SET(set_vflip, FLIP_VERTICAL);
  SET(set_hmirror, MIRROR_HORIZ);
  Serial.printf("Sensor ID 0x%x %s\n", s->id.PID, s->id.PID == OV3660_PID ? "(OV3660)" : "");
  return true;
}

void setup() {
  Serial.begin(115200);
  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(400000);                     // 4x faster OLED updates than the default
  oledOk = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
  pinMode(RED_PIN, OUTPUT);  pinMode(GREEN_PIN, OUTPUT);
  pinMode(BLUE_PIN, OUTPUT); pinMode(BUZZER_PIN, OUTPUT);
  delay(1500);
  Serial.println("\nKidWatch camera starting...");
  rgb(0, 0, 1);
  screen("Starting", "");
  Serial.printf("PSRAM: %u bytes\n", (unsigned)ESP.getPsramSize());

  cameraOk = startCamera();
  if (!cameraOk) {
    Serial.println("Check the ribbon cable and latch, then press reset.");
    rgb(1, 0, 0);
    screen("No camera", "Check ribbon cable");
    return;
  }
  Serial.println("Camera OK");

  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  screen("Wi-Fi...", WIFI_SSID);
  Serial.print("Connecting to Wi-Fi");
  while (WiFi.status() != WL_CONNECTED) { delay(400); Serial.print("."); }
  WiFi.setSleep(false);                      // Wi-Fi power saving = lag spikes
  WiFi.setTxPower(WIFI_TX_POWER);
  startServer();

  Serial.println("\nReady!");
  rgb(0, 1, 0);
  screen("Ready", WiFi.localIP().toString().c_str());
  Serial.print("Stream URL:  http://"); Serial.print(WiFi.localIP()); Serial.println(":81/stream");
  Serial.printf("Wi-Fi signal: %d dBm (better than -70 is good)\n", WiFi.RSSI());
}

void loop() {
  if (cameraOk) {
    if (WiFi.status() != WL_CONNECTED) {
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASS);
      delay(5000);
    } else {
      beacon.beginPacket(WiFi.broadcastIP(), 4210);   // tell the PC where the camera is
      beacon.print("KIDWATCH");
      beacon.endPacket();
    }
  }
  for (int i = 0; i < 5; i++) {                       // 5 x 200 ms
    bool alarm = alarmOn && millis() - alarmSeen < 5000;
    bool pulse = alarm && i % 2 == 0;
    if (!cameraOk) rgb(1, 0, 0);
    else if (alarm) rgb(pulse, 0, 0);
    else rgb(0, 1, 0);
    digitalWrite(BUZZER_PIN, pulse);
    if (i == 0 && cameraOk) {
      if (alarm) screen("ALARM!", "Check the room");
      else screen("All clear", WiFi.localIP().toString().c_str());
    }
    delay(200);
  }
}

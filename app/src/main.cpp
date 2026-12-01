// Phone Mapper: native Windows desktop app.
//
//   phone (browser) --frames--> net::Net --> worker (Python, in WSL)
//                                  |             |
//                               this UI  <-- poses + points
//
// Flags
//   --mock                 run the worker with synthetic data (no GPU needed)
//   --no-worker            do not start a worker; only connect to --worker-url
//   --worker-url <ws://>   worker address (default ws://127.0.0.1:8765)
//   --debug-port <n>       also serve the capture page over HTTP on localhost
//   --replay <folder>      feed an image folder as if it came from the phone
//   --page-frames <folder> let the capture page (opened with &source=frames on the
//                          debug port) replay an image folder instead of a camera
//   --replay-fps <n>, --replay-step <n>
//   --self-test <folder>   start scanning automatically, save screenshots and
//                          summary.json to the folder, then exit
//   --self-test-timeout <seconds>

#include "common.h"

#include <shellapi.h>

#include <algorithm>
#include <chrono>
#include <deque>
#include <mutex>

#include "gl.h"
#include "imgui.h"
#include "imgui_impl_opengl3.h"
#include "imgui_impl_win32.h"
#include "net.h"
#include "platform.h"
#include "qrcodegen.hpp"
#include "scan.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include "viewer.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace {

const wchar_t *kDistro = L"Ubuntu-24.04";
const wchar_t *kWorkerUser = L"mapper";
const float kPanelWidth = 360.0f;

struct Options {
  bool mock = false;
  bool startWorker = true;
  std::string workerUrl = "ws://127.0.0.1:8765";
  int debugPort = -1;
  std::string replayDir;
  std::string pageFramesDir;
  std::string urlFile;  // testing: write the pairing URLs here at start-up
  std::vector<std::string> openPaths;  // --open: files to scan (with --self-test)
  float videoFps = 0;                  // --video-fps: overrides the saved setting
  int detail = -1;      // --detail 0-4 (Low, Medium, High, Ultra, Full); -1 keeps the saved one
  double replayFps = 5;
  int replayStep = 1;
  std::string selfTestDir;
  double selfTestTimeout = 240;
};

Options parseOptions() {
  Options options;
  int argc = 0;
  wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
  auto value = [&](int &i) { return i + 1 < argc ? narrow(argv[++i]) : std::string(); };
  for (int i = 1; i < argc; i++) {
    std::string flag = narrow(argv[i]);
    if (flag == "--mock") options.mock = true;
    else if (flag == "--no-worker") options.startWorker = false;
    else if (flag == "--worker-url") options.workerUrl = value(i);
    else if (flag == "--debug-port") options.debugPort = atoi(value(i).c_str());
    else if (flag == "--replay") options.replayDir = value(i);
    else if (flag == "--page-frames") options.pageFramesDir = value(i);
    else if (flag == "--url-file") options.urlFile = value(i);
    else if (flag == "--open") options.openPaths.push_back(value(i));
    else if (flag == "--video-fps") options.videoFps = (float) atof(value(i).c_str());
    else if (flag == "--detail") options.detail = std::clamp(atoi(value(i).c_str()), 0, 4);
    else if (flag == "--replay-fps") options.replayFps = std::max(0.2, atof(value(i).c_str()));
    else if (flag == "--replay-step") options.replayStep = std::max(1, atoi(value(i).c_str()));
    else if (flag == "--self-test") options.selfTestDir = value(i);
    else if (flag == "--self-test-timeout") options.selfTestTimeout = atof(value(i).c_str());
  }
  LocalFree(argv);
  return options;
}

double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::vector<std::string> listImages(const std::string &directory) {
  std::vector<std::string> names;
  WIN32_FIND_DATAW found;
  HANDLE handle = FindFirstFileW(widen(directory + "\\*").c_str(), &found);
  if (handle == INVALID_HANDLE_VALUE) return names;
  do {
    std::string name = narrow(found.cFileName);
    size_t dot = name.find_last_of('.');
    if (dot == std::string::npos) continue;
    std::string extension = name.substr(dot);
    if (!_stricmp(extension.c_str(), ".png") || !_stricmp(extension.c_str(), ".jpg") ||
        !_stricmp(extension.c_str(), ".jpeg")) {
      names.push_back(name);
    }
  } while (FindNextFileW(handle, &found));
  FindClose(handle);
  std::sort(names.begin(), names.end());
  return names;
}

GLuint makeTexture(const unsigned char *rgb, int width, int height, bool smooth, GLuint reuse = 0) {
  GLuint texture = reuse;
  if (!texture) glGenTextures(1, &texture);
  glBindTexture(GL_TEXTURE_2D, texture);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, smooth ? GL_LINEAR : GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, smooth ? GL_LINEAR : GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, width, height, 0, GL_RGB, GL_UNSIGNED_BYTE, rgb);
  glBindTexture(GL_TEXTURE_2D, 0);
  return texture;
}

/** QR code as a texture: dark modules on white with a two-module quiet zone. */
GLuint makeQrTexture(const std::string &text) {
  using qrcodegen::QrCode;
  QrCode code = QrCode::encodeText(text.c_str(), QrCode::Ecc::MEDIUM);
  const int border = 2, size = code.getSize() + border * 2;
  std::vector<unsigned char> pixels((size_t) size * size * 3, 255);
  for (int y = 0; y < code.getSize(); y++) {
    for (int x = 0; x < code.getSize(); x++) {
      if (!code.getModule(x, y)) continue;
      unsigned char *p = &pixels[((size_t) (y + border) * size + (x + border)) * 3];
      p[0] = p[1] = p[2] = 0;
    }
  }
  return makeTexture(pixels.data(), size, size, false);
}

bool saveScreenshot(const std::string &path, int width, int height) {
  std::vector<unsigned char> pixels((size_t) width * height * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadBuffer(GL_BACK);
  glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
  // OpenGL rows run bottom-up; PNG rows run top-down.
  std::vector<unsigned char> flipped((size_t) width * height * 3);
  for (int y = 0; y < height; y++) {
    memcpy(&flipped[(size_t) y * width * 3], &pixels[(size_t) (height - 1 - y) * width * 3],
           (size_t) width * 3);
  }
  // Encoded in memory because stb's file writer cannot open wide-character paths.
  std::string png;
  auto append = [](void *context, void *data, int size) {
    static_cast<std::string *>(context)->append(static_cast<const char *>(data), (size_t) size);
  };
  if (!stbi_write_png_to_func(append, &png, width, height, 3, flipped.data(), width * 3)) {
    return false;
  }
  return writeFile(path, png);
}

std::string timestamp() {
  SYSTEMTIME t;
  GetLocalTime(&t);
  char text[64];
  snprintf(text, sizeof(text), "%04d%02d%02d-%02d%02d", t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute);
  return text;
}

std::string compactNumber(size_t value) {
  char text[32];
  if (value >= 1000000) snprintf(text, sizeof(text), "%.1fM", value / 1e6);
  else if (value >= 1000) snprintf(text, sizeof(text), "%.1fK", value / 1e3);
  else snprintf(text, sizeof(text), "%zu", value);
  return text;
}

// -- application state ----------------------------------------------------------

struct App {
  Options options;
  HWND window = nullptr;
  HDC dc = nullptr;
  HGLRC glContext = nullptr;
  int width = 1440, height = 900;
  float dpi = 1.0f;
  bool running = true;

  net::Net net;
  net::State state;
  std::string startError;
  Viewer viewer;
  platform::Process worker;
  bool workerStarted = false;
  std::mutex logMutex;
  std::deque<std::string> log;

  net::Result lastResult;
  bool haveResult = false;
  std::deque<double> resultTimes;
  bool loadedFromFile = false;
  std::string fileStatus;
  int density = 2;          // Detail: Low, Medium, High, Ultra, Full
  int keyframeDensity = 1;  // Fewer, Normal, More
  int background = 0;       // Dark, Black, Grey, White
  bool confirmNewScan = false;
  std::vector<std::string> pendingFiles;  // files waiting for that confirmation
  std::vector<std::string> droppedFiles;  // files dragged onto the window
  float videoFps = 3.0f;                  // frames per second of footage taken from videos
  double fileScanStartedAt = 0;
  bool record = false;      // save the next scan's camera frames for troubleshooting
  double lastResultAt = 0;  // when the worker last answered a frame

  GLuint qrTexture = 0, previewTexture = 0;
  std::string qrUrl;
  int previewWidth = 0, previewHeight = 0;

  bool dragOrbit = false, dragPan = false;

  // Replay and self-test.
  std::vector<std::string> replayFiles;
  size_t replayIndex = 0;
  int replayFrameId = 0;
  double replayNext = 0, replayDoneAt = 0;
  double startedAt = 0, nextShot = 0;
  int shotCount = 0;
  bool autoStarted = false;
  std::string finishReason;
  int finishStage = 0;
};

App *g_app = nullptr;

std::string recordingDir() { return platform::appDataDir() + "\\recording"; }

bool scanning(const App &app) {
  return app.state.workerConnected && app.state.workerState == "scanning";
}

void resetMap(App &app) {
  app.viewer.clear();
  app.haveResult = false;
  app.resultTimes.clear();
  app.loadedFromFile = false;
  app.fileStatus.clear();
}

std::string settingsPath() { return platform::appDataDir() + "\\settings.json"; }

void resetViewSettings(App &app) {
  Viewer defaults;
  Viewer &v = app.viewer;
  v.pointSize = defaults.pointSize;
  v.minConfidence = defaults.minConfidence;
  v.colorMode = defaults.colorMode;
  v.brightness = defaults.brightness;
  v.saturation = defaults.saturation;
  v.cutHeight = defaults.cutHeight;
  v.cutFloor = defaults.cutFloor;
  v.maxRange = defaults.maxRange;
  v.fovDegrees = defaults.fovDegrees;
  v.flySpeed = defaults.flySpeed;
  v.cameraSize = defaults.cameraSize;
  v.showCameras = defaults.showCameras;
  app.background = 0;
}

/** Settings are kept between runs in %APPDATA%\PhoneMapper\settings.json. */
void saveSettings(const App &app) {
  if (!app.options.selfTestDir.empty()) return;  // a self-test leaves them alone
  const Viewer &v = app.viewer;
  scan::json settings = {
      {"detail", app.density},          {"keyframes", app.keyframeDensity},
      {"background", app.background},   {"pointSize", v.pointSize},
      {"hideUncertain", v.minConfidence}, {"colour", v.colorMode},
      {"brightness", v.brightness},     {"saturation", v.saturation},
      {"cutCeiling", v.cutHeight},      {"cutFloor", v.cutFloor},
      {"maxRange", v.maxRange},         {"fieldOfView", v.fovDegrees},
      {"flySpeed", v.flySpeed},         {"cameraSize", v.cameraSize},
      {"showCamera", v.showCameras},    {"videoFps", app.videoFps},
  };
  writeFile(settingsPath(), settings.dump(2));
}

void loadSettings(App &app) {
  std::string text;
  if (!readFile(settingsPath(), text)) return;
  scan::json settings = scan::json::parse(text, nullptr, false);
  if (!settings.is_object()) return;
  // Each value is range-checked: the file may be hand-edited or from another version.
  auto number = [&](const char *key, float low, float high, float &target) {
    auto found = settings.find(key);
    if (found != settings.end() && found->is_number()) {
      target = std::clamp(found->get<float>(), low, high);
    }
  };
  auto integer = [&](const char *key, int low, int high, int &target) {
    auto found = settings.find(key);
    if (found != settings.end() && found->is_number_integer()) {
      target = std::clamp(found->get<int>(), low, high);
    }
  };
  Viewer &v = app.viewer;
  integer("detail", 0, 4, app.density);
  integer("keyframes", 0, 2, app.keyframeDensity);
  integer("background", 0, 3, app.background);
  number("pointSize", 0.3f, 4.0f, v.pointSize);
  integer("hideUncertain", 0, 120, v.minConfidence);
  integer("colour", 0, 2, v.colorMode);
  number("brightness", 0.4f, 2.0f, v.brightness);
  number("saturation", 0.0f, 2.0f, v.saturation);
  number("cutCeiling", 0.1f, 1.0f, v.cutHeight);
  number("cutFloor", 0.0f, 0.9f, v.cutFloor);
  number("maxRange", 0.1f, Viewer::kRangeOff, v.maxRange);
  number("fieldOfView", 30.0f, 100.0f, v.fovDegrees);
  number("flySpeed", 0.2f, 5.0f, v.flySpeed);
  number("cameraSize", 0.3f, 4.0f, v.cameraSize);
  number("videoFps", 1.0f, 10.0f, app.videoFps);
  auto show = settings.find("showCamera");
  if (show != settings.end() && show->is_boolean()) v.showCameras = show->get<bool>();
}

// Detail: Low, Medium, High, Ultra, Full. Full enlarges each depth map 2x and
// colours it from a frame twice the model's size.
const int kUpsample[] = {1, 1, 1, 1, 2};

/** Worker options for the Detail and Keyframes settings. */
scan::json scanOptions(const App &app) {
  static const int strides[] = {4, 3, 2, 1, 1};
  // Keyframes: Fewer, Normal, More. A new keyframe is stored after the camera
  // moves this fraction of the scene depth, or turns this many degrees.
  static const double translation[] = {0.18, 0.12, 0.07};
  static const double rotation[] = {14.0, 10.0, 6.0};
  int detail = std::clamp(app.density, 0, 4);
  int spacing = std::clamp(app.keyframeDensity, 0, 2);
  return {{"stride", strides[detail]},
          {"upsample", kUpsample[detail]},
          {"keyframe_translation", translation[spacing]},
          {"keyframe_rotation", rotation[spacing]}};
}

void beginScan(App &app) {
  resetMap(app);
  scan::json options = scanOptions(app);
  // Replayed image folders are already spaced out; do not thin them further.
  if (!app.options.replayDir.empty()) options["prefix_interval"] = 0;
  app.net.startScan(options, app.record ? recordingDir() : std::string(),
                    kUpsample[std::clamp(app.density, 0, 4)] > 1 ? 1280 : 640);
  saveSettings(app);
}

/** Build the map from video and image files (or folders of them) instead of the phone. */
void beginFileScan(App &app, const std::vector<std::string> &windowsPaths) {
  // The worker runs inside WSL, so it needs the files' paths as WSL sees them.
  std::vector<std::string> paths;
  for (const std::string &path : windowsPaths) {
    std::string converted = platform::toWslPath(path);
    if (!converted.empty()) paths.push_back(converted);
  }
  if (paths.empty()) {
    app.fileStatus = "Those files are not on a drive the model can read (network shares are not "
                     "supported). Copy them to this PC first.";
    return;
  }
  resetMap(app);
  app.fileScanStartedAt = now();
  app.net.startFiles(scanOptions(app), paths, app.videoFps);
  app.fileStatus = windowsPaths.size() == 1 ? "Reading " + windowsPaths[0]
                                            : "Reading " + std::to_string(paths.size()) + " files";
  saveSettings(app);
}

/** Start a file scan now, or ask first if that would discard the current map. */
void requestFileScan(App &app, std::vector<std::string> paths) {
  if (paths.empty()) return;
  bool ready = app.state.workerConnected && app.state.workerState == "idle";
  if (!ready) {
    app.fileStatus = app.state.workerState == "scanning"
                         ? "Stop the current scan before opening files."
                         : "The model is not ready yet.";
    return;
  }
  if (app.viewer.keyframeCount()) {
    app.pendingFiles = std::move(paths);
    app.confirmNewScan = true;
  } else {
    beginFileScan(app, paths);
  }
}

void startWorkerProcess(App &app) {
  if (!app.options.startWorker) return;
  const std::string &url = app.options.workerUrl;
  if (url.rfind("ws://127.0.0.1", 0) != 0 && url.rfind("ws://localhost", 0) != 0) return;
  std::string port = "8765";
  size_t colon = url.find(':', 5);
  if (colon != std::string::npos) port = std::to_string(atoi(url.c_str() + colon + 1));

  std::string root = platform::executableDir() + "\\..";
  wchar_t full[32768];
  GetFullPathNameW(widen(root).c_str(), 32768, full, nullptr);
  std::string script = platform::toWslPath(narrow(full)) + "/scripts/run-worker.sh";
  std::wstring command = std::wstring(L"wsl.exe -d ") + kDistro + L" -u " + kWorkerUser +
                         L" -- bash \"" + widen(script) + L"\" --port " + widen(port);
  if (app.options.mock) command += L" --mock";
  std::string error;
  App *self = &app;
  app.workerStarted = app.worker.start(
      command,
      [self](const std::string &line) {
        std::lock_guard<std::mutex> lock(self->logMutex);
        self->log.push_back(line);
        if (self->log.size() > 200) self->log.pop_front();
      },
      error);
  if (!app.workerStarted) app.startError = "Could not start the model worker: " + error;
}

void stopWorkerProcess(App &app) {
  if (!app.workerStarted) return;
  app.worker.stop();
  // Ending wsl.exe does not always end the Linux process behind it.
  platform::runDetached(std::wstring(L"wsl.exe -d ") + kDistro + L" -u " + kWorkerUser +
                        L" -- pkill -f \"python server.py\"");
}

// -- events from the network thread -----------------------------------------------

void pumpNetwork(App &app) {
  app.state = app.net.state();
  for (net::Event &event : app.net.drain()) {
    if (event.kind == net::Event::kKeyframe) {
      app.viewer.addKeyframe(std::move(event.keyframe));
      continue;
    }
    const net::Result &result = event.result;
    app.lastResult = result;
    app.haveResult = true;
    app.lastResultAt = now();
    if (result.state == "tracking") {
      app.resultTimes.push_back(now());
      if (app.resultTimes.size() > 12) app.resultTimes.pop_front();
    }
    if (result.hasIntrinsics) {
      app.viewer.setIntrinsics(result.intrinsics, app.state.hello.width, app.state.hello.height);
    }
    if (result.hasUp) app.viewer.setUp(&result.up);
    if (result.hasPose) app.viewer.setLivePose(result.pose);
  }

  if (!app.state.phoneUrl.empty() && app.state.phoneUrl != app.qrUrl) {
    if (app.qrTexture) glDeleteTextures(1, &app.qrTexture);
    app.qrTexture = makeQrTexture(app.state.phoneUrl);
    app.qrUrl = app.state.phoneUrl;
  }

  std::string image;
  if (app.net.takePreview(image)) {
    int w = 0, h = 0, channels = 0;
    unsigned char *rgb = stbi_load_from_memory((const unsigned char *) image.data(),
                                               (int) image.size(), &w, &h, &channels, 3);
    if (rgb) {
      app.previewTexture = makeTexture(rgb, w, h, true, app.previewTexture);
      app.previewWidth = w;
      app.previewHeight = h;
      stbi_image_free(rgb);
    }
  }
}

// -- replay and self-test ------------------------------------------------------------

void pumpReplay(App &app) {
  if (app.replayFiles.empty() || !scanning(app)) return;
  double t = now();
  if (app.replayIndex >= app.replayFiles.size()) {
    if (app.replayDoneAt == 0) app.replayDoneAt = t;
    return;
  }
  if (t < app.replayNext) return;
  app.replayNext = t + 1.0 / app.options.replayFps;
  std::string bytes;
  if (readFile(app.options.replayDir + "\\" + app.replayFiles[app.replayIndex], bytes)) {
    scan::json header = {{"type", "frame"},
                         {"id", app.replayFrameId++},
                         {"t", (long long) (t * 1000)},
                         {"up", {0, -1, 0}}};
    app.net.injectFrame(scan::pack(header, bytes));
  }
  app.replayIndex += (size_t) app.options.replayStep;
}

void writeSummary(App &app) {
  const net::State &s = app.state;
  double fps = 0;
  if (app.resultTimes.size() >= 3) {
    fps = (app.resultTimes.size() - 1) / (app.resultTimes.back() - app.resultTimes.front());
  }
  scan::json summary = {
      {"reason", app.finishReason},
      {"seconds", now() - app.startedAt},
      {"worker",
       {{"connected", s.workerConnected},
        {"state", s.workerState},
        {"message", s.workerMessage},
        {"device", s.hello.device},
        {"backend", s.hello.backend},
        {"mock", s.hello.mock}}},
      {"frames_sent", app.replayFrameId},
      {"frames_from_phone", s.framesFromPhone},
      {"frames_dropped", s.framesDropped},
      {"last_result_state", app.haveResult ? app.lastResult.state : ""},
      {"last_result_ms", app.haveResult ? app.lastResult.ms : 0.0},
      {"fps", fps},
      {"viewer",
       {{"keyframes", app.viewer.keyframeCount()},
        {"points", app.viewer.pointCount()},
        {"trail", app.viewer.trailLength()},
        {"scale", app.viewer.scale()},
        {"up", app.viewer.meta().up}}},
      {"phone_url", s.phoneUrl},
      {"last_error", s.lastError},
      {"start_error", app.startError},
  };
  writeFile(app.options.selfTestDir + "\\summary.json", summary.dump(2));
}

/** Called once per frame after drawing, before the buffers are swapped. */
void pumpSelfTest(App &app) {
  if (app.options.selfTestDir.empty()) return;
  double t = now();
  auto shot = [&](const char *label) {
    char name[64];
    snprintf(name, sizeof(name), "\\%02d-%s.png", app.shotCount++, label);
    saveScreenshot(app.options.selfTestDir + name, app.width, app.height);
  };

  if (app.finishStage == 0) {
    if (!app.autoStarted && app.state.workerConnected && app.state.workerState == "idle") {
      app.autoStarted = true;
      if (app.options.openPaths.empty()) beginScan(app);
      else beginFileScan(app, app.options.openPaths);
    }
    // A file scan is over when the worker has gone back to idle after working.
    if (app.autoStarted && !app.options.openPaths.empty() && app.replayDoneAt == 0 &&
        app.state.workerState == "idle" && t - app.fileScanStartedAt > 5) {
      app.replayDoneAt = t;
    }
    if (app.autoStarted && t >= app.nextShot) {
      app.nextShot = t + 4;
      shot("progress");
    }
    if (t - app.startedAt > app.options.selfTestTimeout) app.finishReason = "timeout";
    else if (app.state.workerState == "error") app.finishReason = "worker error";
    else if (!app.startError.empty()) app.finishReason = "start error";
    else if (app.replayDoneAt != 0 && app.state.backlog == 0 && t - app.replayDoneAt > 4 &&
             t - app.lastResultAt > 3) {
      app.finishReason = "replay complete";  // every queued frame has been answered
    }
    if (!app.finishReason.empty()) {
      app.viewer.follow = false;
      app.viewer.fitView();
      app.finishStage = 1;  // the next frame is drawn with the fitted view
    }
    return;
  }
  if (app.finishStage == 1) {
    shot("final");
    app.viewer.topView();
    app.viewer.cutHeight = 0.6f;  // slice the ceiling off so rooms show from above
    app.viewer.showCameras = false;
    app.finishStage = 2;
    return;
  }
  if (app.finishStage == 2) {
    shot("final-top");
    app.viewer.colorMode = 1;  // exercise the height colouring too
    app.finishStage = 3;
    return;
  }
  shot("final-height");
  writeSummary(app);
  app.running = false;
}

// -- user interface -------------------------------------------------------------------

void dot(const ImVec4 &colour) {
  ImVec2 p = ImGui::GetCursorScreenPos();
  float size = ImGui::GetTextLineHeight();
  ImGui::GetWindowDrawList()->AddCircleFilled({p.x + size * 0.4f, p.y + size * 0.55f}, size * 0.28f,
                                              ImGui::ColorConvertFloat4ToU32(colour));
  ImGui::Dummy({size * 0.9f, size});
  ImGui::SameLine();
}

const ImVec4 kOk{0.20f, 0.83f, 0.60f, 1}, kBusy{0.98f, 0.75f, 0.14f, 1}, kBad{0.97f, 0.44f, 0.44f, 1},
    kIdle{0.33f, 0.38f, 0.48f, 1}, kMuted{0.60f, 0.64f, 0.71f, 1}, kAccent{0.49f, 0.83f, 0.99f, 1};

void heading(const char *text) {
  ImGui::Dummy({0, 6});
  ImGui::Separator();
  ImGui::Dummy({0, 2});
  ImGui::TextColored(kMuted, "%s", text);
}

void hint(const std::string &text) {
  if (text.empty()) return;
  ImGui::PushStyleColor(ImGuiCol_Text, kMuted);
  ImGui::TextWrapped("%s", text.c_str());
  ImGui::PopStyleColor();
}

void exportPly(App &app) {
  std::string path = platform::saveDialog(app.window, L"PLY point cloud\0*.ply\0", L"ply",
                                          "scan-" + timestamp() + ".ply");
  if (path.empty()) return;
  std::string data = scan::buildPly(app.viewer.keyframes(), app.viewer.minConfidence,
                                    app.viewer.rotation());
  app.fileStatus = writeFile(path, data) ? "Exported the visible points to " + path
                                         : "Could not write " + path;
}

void saveScan(App &app) {
  std::string path = platform::saveDialog(app.window, L"Phone Mapper scan\0*.pmscan\0", L"pmscan",
                                          "scan-" + timestamp() + ".pmscan");
  if (path.empty()) return;
  std::string data = scan::buildScan(app.viewer.meta(), app.viewer.keyframes());
  app.fileStatus = writeFile(path, data) ? "Saved to " + path : "Could not write " + path;
}

void openScan(App &app) {
  if (scanning(app)) {
    app.fileStatus = "Stop the current scan before opening a saved one.";
    return;
  }
  std::string path = platform::openDialog(app.window, L"Phone Mapper scan\0*.pmscan\0");
  if (path.empty()) return;
  std::string bytes;
  if (!readFile(path, bytes)) {
    app.fileStatus = "Could not read " + path;
    return;
  }
  try {
    scan::ScanMeta meta;
    std::vector<scan::Keyframe> keyframes;
    scan::parseScan(bytes, meta, keyframes);
    resetMap(app);
    app.viewer.setUp(&meta.up);
    app.viewer.setIntrinsics(meta.intrinsics, meta.width, meta.height);
    for (scan::Keyframe &keyframe : keyframes) app.viewer.addKeyframe(std::move(keyframe));
    app.viewer.fitView();
    app.loadedFromFile = true;
    app.fileStatus = "Opened " + path;
  } catch (const std::exception &error) {
    app.fileStatus = std::string("Could not open that file: ") + error.what();
  }
}

void scanStatus(App &app, std::string &headline, std::string &detail) {
  const net::State &s = app.state;
  if (!scanning(app)) {
    if (app.viewer.keyframeCount()) {
      headline = app.loadedFromFile ? "Showing a saved scan." : "Scan stopped.";
      detail = s.workerMessage;  // e.g. "Finished: 240 frames processed."
    } else if (!s.workerConnected || s.workerState == "loading") {
      headline = "Waiting for the model.";
    } else if (s.workerState == "error") {
      headline = "Fix the model error above, then restart the app.";
    } else {
      headline = s.phoneConnected ? "Ready. Press Start scan." : "Model ready. Connect your phone.";
    }
    return;
  }
  if (s.fileScan) {
    if (app.haveResult && app.lastResult.total > 0) {
      headline = "Reading files: frame " + std::to_string(app.lastResult.done) + " of " +
                 std::to_string(app.lastResult.total);
    } else {
      headline = "Reading files...";
    }
    detail = "The map builds as the frames are processed. Stop scan ends it early and keeps "
             "what is done.";
    return;
  }
  bool replay = !app.replayFiles.empty();
  if (!s.phoneConnected && !replay && !app.haveResult) {
    headline = "Waiting for camera frames...";
    detail = "Open the page on your phone and tap Start camera.";
  } else if (!app.haveResult || app.lastResult.state == "initialising" ||
             app.lastResult.state == "skipped") {
    headline = "Getting started: " + std::to_string(app.haveResult ? app.lastResult.pending : 0) +
               "/" + std::to_string(s.hello.prefix) + " views";
    detail = "Step slowly sideways with the phone. Turning on the spot gives the model nothing to measure.";
  } else if (app.lastResult.state == "full") {
    headline = "This scan is full.";
    detail = "Save or export it, then start a new scan to continue.";
  } else if (s.draining) {
    headline = "Finishing: " + std::to_string(s.backlog) + " frames left";
    detail = "The scan stops by itself when they are done. Press Stop now to discard them.";
  } else if (app.lastResult.state == "tracking" && app.lastResult.ms > 1500) {
    headline = "Mapping, but the model is slow";
    char text[160];
    snprintf(text, sizeof(text),
             "The last frame took %.1f s. The graphics card is probably out of memory: close "
             "other apps that use it (browser tabs with video, games).",
             app.lastResult.ms / 1000);
    detail = text;
  } else if (s.backlog > 15) {
    // Every frame is processed in order, so walking faster than the model
    // can keep up builds a queue rather than breaking the map.
    headline = "Mapping, " + std::to_string(s.backlog) + " frames behind";
    detail = "The map is catching up with the phone. Pause for a moment, or keep going and "
             "let it finish afterwards.";
  } else if (!replay && s.secondsSinceFrame > 3) {
    headline = "No frames from the phone";
    detail = s.phoneConnected
                 ? "The camera page is paused or the phone's Wi-Fi is too weak here."
                 : "The phone lost its connection (out of Wi-Fi range?). It resumes when it reconnects.";
  } else {
    headline = "Mapping";
    detail = "New areas appear as the phone moves. Go slowly and overlap what you have already covered.";
  }
}

void drawPanel(App &app) {
  const net::State &s = app.state;
  float panel = kPanelWidth * app.dpi;
  ImGui::SetNextWindowPos({0, 0});
  ImGui::SetNextWindowSize({panel, (float) app.height});
  ImGui::Begin("panel", nullptr,
               ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                   ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus);

  ImGui::TextUnformatted("Phone Mapper");
  if (app.options.mock) {
    ImGui::SameLine();
    ImGui::TextColored(kBusy, "  mock data");
  }

  // 1 - connect ----------------------------------------------------------------
  heading("1 - CONNECT YOUR PHONE");
  if (!app.startError.empty()) ImGui::TextColored(kBad, "%s", app.startError.c_str());
  if (app.qrTexture) {
    float size = 150 * app.dpi;
    ImGui::Image((ImTextureID) (intptr_t) app.qrTexture, {size, size});
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + panel - size - 44 * app.dpi);
    ImGui::TextColored(kMuted, "%s",
                       "Scan with the phone (same Wi-Fi as this PC). The first time, the "
                       "browser shows a security warning: tap Advanced, then Proceed "
                       "(Chrome) or Accept the Risk (Firefox, where the page is titled "
                       "\"Secure connection failed\").");
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();
    ImGui::PushStyleColor(ImGuiCol_Text, kAccent);
    ImGui::TextWrapped("%s", s.phoneUrl.c_str());
    ImGui::PopStyleColor();
    if (ImGui::SmallButton("Copy link")) ImGui::SetClipboardText(s.phoneUrl.c_str());
  }
  dot(s.phoneConnected ? kOk : kIdle);
  ImGui::TextUnformatted(s.phoneConnected ? "Phone connected" : "Phone not connected");

  std::string workerDetail;
  bool workerBad = false;
  bool workerDied = app.workerStarted && !app.worker.running() && !s.workerConnected;
  if (!s.workerConnected) {
    dot(workerDied ? kBad : kBusy);
    ImGui::TextUnformatted(workerDied ? "Model worker is not running" : "Starting the model worker...");
    if (workerDied) {
      workerBad = true;
      workerDetail = "The worker stopped (exit code " + std::to_string(app.worker.exitCode()) +
                     "). See the worker log below.";
    }
  } else if (s.workerState == "loading") {
    dot(kBusy);
    ImGui::TextUnformatted("Loading the model (about half a minute)...");
  } else if (s.workerState == "error") {
    dot(kBad);
    ImGui::TextUnformatted("The model reported an error");
    workerBad = true;
    workerDetail = s.workerMessage;
  } else {
    dot(kOk);
    ImGui::TextUnformatted(scanning(app) ? "Model running" : "Model ready");
    if (s.hello.valid) {
      workerDetail = s.hello.mock ? "Synthetic test data" : s.hello.device + " - " + s.hello.backend;
    }
  }
  if (!workerDetail.empty()) {
    ImGui::PushStyleColor(ImGuiCol_Text, workerBad ? kBad : kMuted);
    ImGui::TextWrapped("%s", workerDetail.c_str());
    ImGui::PopStyleColor();
  }

  // 2 - scan -------------------------------------------------------------------
  heading("2 - SCAN");
  bool ready = s.workerConnected && (s.workerState == "idle" || s.workerState == "scanning");
  ImGui::BeginDisabled(!ready);
  if (scanning(app)) {
    ImGui::PushStyleColor(ImGuiCol_Button, {0.35f, 0.14f, 0.17f, 1});
    // First press finishes the frames already received; a second press discards them.
    if (s.draining) {
      if (ImGui::Button("Stop now", {130 * app.dpi, 0})) app.net.stopScan(false);
    } else if (ImGui::Button("Stop scan", {130 * app.dpi, 0})) {
      app.net.stopScan(true);
    }
    ImGui::PopStyleColor();
  } else {
    ImGui::PushStyleColor(ImGuiCol_Button, {0.16f, 0.45f, 0.62f, 1});
    if (ImGui::Button("Start scan", {130 * app.dpi, 0})) {
      if (app.viewer.keyframeCount()) app.confirmNewScan = true;
      else beginScan(app);
    }
    ImGui::PopStyleColor();
  }
  ImGui::EndDisabled();
  ImGui::SameLine();
  ImGui::BeginDisabled(scanning(app));
  ImGui::SetNextItemWidth(110 * app.dpi);
  ImGui::Combo("Detail", &app.density, "Low\0Medium\0High\0Ultra\0Full\0");
  ImGui::SetNextItemWidth(110 * app.dpi);
  ImGui::Combo("Keyframes", &app.keyframeDensity, "Fewer\0Normal\0More\0");
  ImGui::Checkbox("Record camera frames", &app.record);
  ImGui::EndDisabled();

  // Or build the map from files instead of the live phone.
  ImGui::BeginDisabled(!(s.workerConnected && s.workerState == "idle"));
  if (ImGui::Button("Open video...")) {
    requestFileScan(app, platform::openDialogMulti(
                             app.window,
                             L"Videos\0*.mp4;*.mov;*.m4v;*.avi;*.mkv;*.webm;*.3gp;*.mts\0All files\0*.*\0"));
  }
  ImGui::SameLine();
  if (ImGui::Button("Open images...")) {
    requestFileScan(app, platform::openDialogMulti(
                             app.window,
                             L"Images\0*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff\0All files\0*.*\0"));
  }
  ImGui::SetNextItemWidth(110 * app.dpi);
  ImGui::SliderFloat("Video frames/s", &app.videoFps, 1.0f, 10.0f, "%.0f");
  ImGui::EndDisabled();
  hint("Videos, images or a folder of images can also be dropped onto this window. Images are "
       "used in name order and should overlap like frames of a walk-through. Landscape "
       "videos work best.");
  if (app.density == 4) {
    hint("Full colours the map from sharper 1280x720 phone frames: four times the points of "
         "Ultra, about 9 MB of memory per keyframe. Best for one or two rooms, on good Wi-Fi.");
  }
  if (app.keyframeDensity != 1) {
    hint(app.keyframeDensity == 2
             ? "More keyframes: denser coverage from more viewpoints; the 1024-keyframe limit is "
               "reached sooner."
             : "Fewer keyframes: a longer walk fits in one scan, with sparser coverage.");
  }
  if (app.record) {
    hint("For troubleshooting: the next scan's camera images are saved to " + recordingDir() +
         " (replacing the previous recording).");
  }

  std::string headline, detail;
  scanStatus(app, headline, detail);
  ImGui::Dummy({0, 2});
  ImGui::TextWrapped("%s", headline.c_str());
  hint(detail);

  double fps = 0;
  if (app.resultTimes.size() >= 3 && scanning(app)) {
    fps = (app.resultTimes.size() - 1) / (app.resultTimes.back() - app.resultTimes.front());
  }
  ImGui::Dummy({0, 2});
  if (ImGui::BeginTable("stats", 4)) {
    ImGui::TableNextColumn();
    ImGui::TextColored(kMuted, "Keyframes");
    ImGui::Text("%zu/%d", app.viewer.keyframeCount(), s.hello.capacity);
    ImGui::TableNextColumn();
    ImGui::TextColored(kMuted, "Points");
    ImGui::TextUnformatted(compactNumber(app.viewer.pointCount()).c_str());
    ImGui::TableNextColumn();
    ImGui::TextColored(kMuted, "Speed");
    if (fps > 0) ImGui::Text("%.1f fps", fps);
    else ImGui::TextUnformatted("-");
    ImGui::TableNextColumn();
    ImGui::TextColored(kMuted, "Behind");
    if (scanning(app)) ImGui::Text("%zu", s.backlog);
    else ImGui::TextUnformatted("-");
    ImGui::EndTable();
  }
  if (app.previewTexture && app.previewHeight > 0) {
    float width = panel - 32 * app.dpi;
    ImGui::Image((ImTextureID) (intptr_t) app.previewTexture,
                 {width, width * app.previewHeight / (float) app.previewWidth});
  }

  // 3 - view -------------------------------------------------------------------
  heading("3 - VIEW");
  Viewer &view = app.viewer;
  const float sliderWidth = 170 * app.dpi;
  auto slider = [&](const char *label, float *value, float low, float high, const char *format) {
    ImGui::SetNextItemWidth(sliderWidth);
    ImGui::SliderFloat(label, value, low, high, format);
  };
  if (ImGui::Button("Fit view")) view.fitView();
  ImGui::SameLine();
  if (ImGui::Button("Top view")) view.topView();
  ImGui::SameLine();
  if (ImGui::Button("Reset settings")) resetViewSettings(app);
  ImGui::Checkbox("Show camera (C)", &view.showCameras);
  ImGui::SameLine();
  ImGui::Checkbox("Follow phone", &view.follow);

  ImGui::SetNextItemOpen(true, ImGuiCond_FirstUseEver);
  if (ImGui::CollapsingHeader("Points")) {
    slider("Point size", &view.pointSize, 0.3f, 4.0f, "%.1f");
    ImGui::SetNextItemWidth(sliderWidth);
    ImGui::SliderInt("Hide uncertain", &view.minConfidence, 0, 120);
    ImGui::SetNextItemWidth(sliderWidth);
    ImGui::Combo("Colour", &view.colorMode, "Photo\0Height\0Confidence\0");
    slider("Brightness", &view.brightness, 0.4f, 2.0f, "%.2f");
    slider("Saturation", &view.saturation, 0.0f, 2.0f, "%.2f");
  }
  ImGui::SetNextItemOpen(true, ImGuiCond_FirstUseEver);
  if (ImGui::CollapsingHeader("Slice")) {
    // Indoors the ceiling hides everything from above; these slice the scene by height.
    slider("Cut ceiling", &view.cutHeight, 0.1f, 1.0f, view.cutHeight >= 0.999f ? "off" : "%.2f");
    slider("Cut floor", &view.cutFloor, 0.0f, 0.9f, view.cutFloor <= 0.001f ? "off" : "%.2f");
    // Far-away points are the least accurate ones in every keyframe.
    slider("Max range", &view.maxRange, 0.1f, Viewer::kRangeOff,
           view.maxRange >= Viewer::kRangeOff ? "off" : "%.2f");
    hint("Max range hides points that were far from the camera when it saw them, which are the "
         "least accurate.");
  }
  if (ImGui::CollapsingHeader("Camera and scene")) {
    slider("Field of view", &view.fovDegrees, 30.0f, 100.0f, "%.0f deg");
    slider("Fly speed", &view.flySpeed, 0.2f, 5.0f, "%.1f");
    slider("Camera size", &view.cameraSize, 0.3f, 4.0f, "%.1f");
    ImGui::SetNextItemWidth(sliderWidth);
    ImGui::Combo("Background", &app.background, "Dark\0Black\0Grey\0White\0");
  }
  hint("Drag to orbit, right-drag to pan, scroll to zoom. W A S D and Q E fly (Shift is faster). "
       "Double-click a point to orbit around it. C shows or hides the camera.");

  // files ----------------------------------------------------------------------
  heading("FILES");
  bool hasMap = app.viewer.keyframeCount() > 0;
  ImGui::BeginDisabled(!hasMap);
  if (ImGui::Button("Export PLY...")) exportPly(app);
  ImGui::SameLine();
  if (ImGui::Button("Save scan...")) saveScan(app);
  ImGui::EndDisabled();
  ImGui::SameLine();
  if (ImGui::Button("Open scan...")) openScan(app);
  hint(app.fileStatus);

  ImGui::Dummy({0, 6});
  if (ImGui::CollapsingHeader("Worker log")) {
    std::lock_guard<std::mutex> lock(app.logMutex);
    ImGui::BeginChild("log", {0, 220 * app.dpi}, ImGuiChildFlags_Borders,
                      ImGuiWindowFlags_HorizontalScrollbar);
    for (const std::string &line : app.log) ImGui::TextUnformatted(line.c_str());
    if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 4) ImGui::SetScrollHereY(1.0f);
    ImGui::EndChild();
    if (!s.lastError.empty()) hint("Last network message: " + s.lastError);
  }

  if (app.confirmNewScan) {
    ImGui::OpenPopup("Start a new scan?");
    app.confirmNewScan = false;
  }
  if (ImGui::BeginPopupModal("Start a new scan?", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
    ImGui::TextUnformatted("The current map will be cleared. Save or export it first if you want to keep it.");
    ImGui::Dummy({0, 4});
    if (ImGui::Button("Clear and start")) {
      if (app.pendingFiles.empty()) beginScan(app);
      else beginFileScan(app, app.pendingFiles);
      app.pendingFiles.clear();
      ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel")) {
      app.pendingFiles.clear();
      ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
  }
  ImGui::End();

  if (!app.viewer.keyframeCount()) {
    // Centred hint over the empty 3D area.
    const char *title = "No map yet";
    const char *body = "Connect your phone, press Start scan, then walk slowly around the room.";
    ImVec2 centre{panel + (app.width - panel) / 2, app.height / 2.0f};
    ImDrawList *draw = ImGui::GetBackgroundDrawList();
    ImVec2 a = ImGui::CalcTextSize(title), b = ImGui::CalcTextSize(body);
    draw->AddText({centre.x - a.x / 2, centre.y - a.y - 4}, IM_COL32(232, 234, 240, 255), title);
    draw->AddText({centre.x - b.x / 2, centre.y + 4}, IM_COL32(154, 163, 181, 255), body);
  }
}

void handleViewerInput(App &app, float dt) {
  ImGuiIO &io = ImGui::GetIO();
  float panel = kPanelWidth * app.dpi;
  bool overViewport = !io.WantCaptureMouse && io.MousePos.x >= panel;
  if (overViewport && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) app.dragOrbit = true;
  if (overViewport && (ImGui::IsMouseClicked(ImGuiMouseButton_Right) ||
                       ImGui::IsMouseClicked(ImGuiMouseButton_Middle))) {
    app.dragPan = true;
  }
  if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) app.dragOrbit = false;
  if (!ImGui::IsMouseDown(ImGuiMouseButton_Right) && !ImGui::IsMouseDown(ImGuiMouseButton_Middle)) {
    app.dragPan = false;
  }
  if (app.dragOrbit && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
    app.viewer.orbit(io.MouseDelta.x, io.MouseDelta.y);
  }
  if (app.dragPan && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
    app.viewer.pan(io.MouseDelta.x, io.MouseDelta.y);
  }
  if (overViewport && io.MouseWheel != 0) app.viewer.zoom(io.MouseWheel);
  if (overViewport && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
    app.viewer.focusAt(io.MousePos.x - panel, io.MousePos.y);
  }
  if (!io.WantCaptureKeyboard && !io.KeyCtrl && !io.KeyAlt) {
    auto axis = [](ImGuiKey plus, ImGuiKey minus) {
      return (ImGui::IsKeyDown(plus) ? 1.0f : 0.0f) - (ImGui::IsKeyDown(minus) ? 1.0f : 0.0f);
    };
    if (ImGui::IsKeyPressed(ImGuiKey_C, false)) app.viewer.showCameras = !app.viewer.showCameras;
    app.viewer.fly(axis(ImGuiKey_D, ImGuiKey_A), axis(ImGuiKey_E, ImGuiKey_Q),
                   axis(ImGuiKey_W, ImGuiKey_S), dt, io.KeyShift);
  }
}

// -- window ---------------------------------------------------------------------------

LRESULT CALLBACK windowProc(HWND hwnd, UINT message, WPARAM wParam, LPARAM lParam) {
  if (ImGui_ImplWin32_WndProcHandler(hwnd, message, wParam, lParam)) return 1;
  switch (message) {
    case WM_SIZE:
      if (g_app && wParam != SIZE_MINIMIZED) {
        g_app->width = std::max(1, (int) LOWORD(lParam));
        g_app->height = std::max(1, (int) HIWORD(lParam));
      }
      return 0;
    case WM_GETMINMAXINFO:
      reinterpret_cast<MINMAXINFO *>(lParam)->ptMinTrackSize = {900, 600};
      return 0;
    case WM_DROPFILES: {
      // Videos, images or folders dragged onto the window; handled in the main loop.
      HDROP drop = (HDROP) wParam;
      UINT count = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
      for (UINT i = 0; g_app && i < count; i++) {
        std::wstring path(DragQueryFileW(drop, i, nullptr, 0), L'\0');
        DragQueryFileW(drop, i, path.data(), (UINT) path.size() + 1);
        g_app->droppedFiles.push_back(narrow(path));
      }
      DragFinish(drop);
      return 0;
    }
    case WM_CLOSE:
      if (g_app) g_app->running = false;
      return 0;
    case WM_DESTROY:
      PostQuitMessage(0);
      return 0;
  }
  return DefWindowProcW(hwnd, message, wParam, lParam);
}

bool createWindow(App &app, std::string &error) {
  ImGui_ImplWin32_EnableDpiAwareness();
  WNDCLASSEXW windowClass{};
  windowClass.cbSize = sizeof(windowClass);
  windowClass.style = CS_OWNDC | CS_DBLCLKS;
  windowClass.lpfnWndProc = windowProc;
  windowClass.hInstance = GetModuleHandleW(nullptr);
  windowClass.hCursor = LoadCursorW(nullptr, IDC_ARROW);
  windowClass.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
  windowClass.lpszClassName = L"PhoneMapperWindow";
  RegisterClassExW(&windowClass);
  app.window = CreateWindowExW(0, windowClass.lpszClassName, L"Phone Mapper 0.1.0", WS_OVERLAPPEDWINDOW,
                               CW_USEDEFAULT, CW_USEDEFAULT, 1440, 900, nullptr, nullptr,
                               windowClass.hInstance, nullptr);
  if (!app.window) {
    error = "Could not create the window.";
    return false;
  }
  app.dc = GetDC(app.window);
  PIXELFORMATDESCRIPTOR format{};
  format.nSize = sizeof(format);
  format.nVersion = 1;
  format.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
  format.iPixelType = PFD_TYPE_RGBA;
  format.cColorBits = 32;
  format.cDepthBits = 24;
  format.cStencilBits = 8;
  int chosen = ChoosePixelFormat(app.dc, &format);
  if (!chosen || !SetPixelFormat(app.dc, chosen, &format)) {
    error = "This display does not offer a suitable OpenGL pixel format.";
    return false;
  }
  app.glContext = wglCreateContext(app.dc);
  if (!app.glContext || !wglMakeCurrent(app.dc, app.glContext)) {
    error = "Could not create an OpenGL context.";
    return false;
  }
  // Upgrade the legacy context to OpenGL 3.3 core, where point sprites (used
  // for round points) are always available.
  typedef HGLRC(WINAPI * CreateContextAttribs)(HDC, HGLRC, const int *);
  auto createContextAttribs =
      (CreateContextAttribs) wglGetProcAddress("wglCreateContextAttribsARB");
  HGLRC core = nullptr;
  if (createContextAttribs) {
    const int attributes[] = {0x2091 /* major */, 3, 0x2092 /* minor */, 3,
                              0x9126 /* profile mask */, 0x0001 /* core */, 0};
    core = createContextAttribs(app.dc, nullptr, attributes);
  }
  if (core) {
    wglMakeCurrent(nullptr, nullptr);
    wglDeleteContext(app.glContext);
    app.glContext = core;
    wglMakeCurrent(app.dc, app.glContext);
  } else {
    glEnable(0x8861 /* GL_POINT_SPRITE: needed for gl_PointCoord in legacy contexts */);
  }
  if (const char *missing = gl::load()) {
    error = std::string("The graphics driver lacks OpenGL 3.3 (missing ") + missing + ").";
    return false;
  }
  typedef BOOL(WINAPI * SwapInterval)(int);
  if (auto swapInterval = (SwapInterval) wglGetProcAddress("wglSwapIntervalEXT")) swapInterval(1);

  app.dpi = ImGui_ImplWin32_GetDpiScaleForHwnd(app.window);
  RECT client;
  GetClientRect(app.window, &client);
  app.width = std::max(1L, client.right);
  app.height = std::max(1L, client.bottom);
  return true;
}

void setupImGui(App &app) {
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGuiIO &io = ImGui::GetIO();
  io.IniFilename = nullptr;  // fixed layout; nothing to remember
  io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
  ImGui::StyleColorsDark();
  ImGuiStyle &style = ImGui::GetStyle();
  style.WindowRounding = 0;
  style.FrameRounding = 5;
  style.GrabRounding = 5;
  style.WindowPadding = {16, 14};
  style.ItemSpacing = {8, 7};
  style.FramePadding = {9, 5};
  style.Colors[ImGuiCol_WindowBg] = {0.09f, 0.10f, 0.13f, 1};
  style.ScaleAllSizes(app.dpi);
  if (GetFileAttributesW(L"C:\\Windows\\Fonts\\segoeui.ttf") != INVALID_FILE_ATTRIBUTES) {
    io.Fonts->AddFontFromFileTTF("C:\\Windows\\Fonts\\segoeui.ttf", 17.0f * app.dpi);
  }
  ImGui_ImplWin32_InitForOpenGL(app.window);
  ImGui_ImplOpenGL3_Init("#version 330");
}

}  // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
  App app;
  g_app = &app;
  app.options = parseOptions();
  // A self-test must not depend on, or change, the user's saved settings.
  if (app.options.selfTestDir.empty()) loadSettings(app);
  if (app.options.detail >= 0) app.density = app.options.detail;
  if (app.options.videoFps > 0) app.videoFps = std::clamp(app.options.videoFps, 1.0f, 30.0f);
  app.startedAt = now();

  std::string error;
  if (!createWindow(app, error)) {
    MessageBoxW(nullptr, widen(error).c_str(), L"Phone Mapper", MB_ICONERROR);
    return 1;
  }
  setupImGui(app);
  if (!app.viewer.init(error)) {
    MessageBoxW(nullptr, widen("Could not prepare the 3D view:\n" + error).c_str(), L"Phone Mapper",
                MB_ICONERROR);
    return 1;
  }

  std::string root = platform::executableDir() + "\\..";
  net::Config config;
  config.workerUrl = app.options.workerUrl;
  config.webDir = root + "\\app\\web";
  config.dataDir = platform::appDataDir();
  config.debugPort = app.options.debugPort;
  config.framesDir = app.options.pageFramesDir;
  if (!app.net.start(config, app.startError)) {
    // The window still opens so the message can be read.
  }
  if (!app.options.urlFile.empty()) {
    net::State started = app.net.state();
    writeFile(app.options.urlFile, started.phoneUrl + "\n" + started.debugUrl + "\n");
  }
  startWorkerProcess(app);
  if (!app.options.replayDir.empty()) app.replayFiles = listImages(app.options.replayDir);
  if (!app.options.selfTestDir.empty()) {
    CreateDirectoryW(widen(app.options.selfTestDir).c_str(), nullptr);
  }

  DragAcceptFiles(app.window, TRUE);
  ShowWindow(app.window, SW_SHOWDEFAULT);
  UpdateWindow(app.window);

  double last = now(), lastActivity = now(), lastDraw = 0;
  while (app.running) {
    MSG message;
    while (PeekMessageW(&message, nullptr, 0, 0, PM_REMOVE)) {
      bool input = (message.message >= WM_MOUSEFIRST && message.message <= WM_MOUSELAST) ||
                   (message.message >= WM_KEYFIRST && message.message <= WM_KEYLAST) ||
                   message.message == WM_SIZE || message.message == WM_PAINT;
      if (input) lastActivity = now();
      TranslateMessage(&message);
      DispatchMessageW(&message);
      if (message.message == WM_QUIT) app.running = false;
    }
    if (!app.running) break;
    if (IsIconic(app.window)) {
      // Keep the map growing while minimised, without burning the GPU.
      pumpNetwork(app);
      pumpReplay(app);
      Sleep(30);
      continue;
    }
    pumpNetwork(app);
    pumpReplay(app);
    if (!app.droppedFiles.empty()) {
      std::vector<std::string> dropped;
      dropped.swap(app.droppedFiles);
      requestFileScan(app, std::move(dropped));
      lastActivity = now();
    }

    // The model shares this GPU, so the map is only redrawn at full rate while
    // something is moving: recent input, follow mode or a self-test. Otherwise
    // a few frames per second are enough to show new keyframes as they arrive.
    double t = now();
    bool active = t - lastActivity < 0.6 || app.viewer.follow || !app.options.selfTestDir.empty();
    if (!active && t - lastDraw < 0.15) {
      Sleep(10);
      continue;
    }
    lastDraw = t;
    float dt = (float) std::min(0.1, t - last);
    last = t;

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    drawPanel(app);
    handleViewerInput(app, dt);
    ImGui::Render();

    glViewport(0, 0, app.width, app.height);
    static const float backgrounds[4][3] = {
        {0.059f, 0.067f, 0.082f}, {0, 0, 0}, {0.35f, 0.36f, 0.38f}, {1, 1, 1}};
    const float *background = backgrounds[std::clamp(app.background, 0, 3)];
    glClearColor(background[0], background[1], background[2], 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    int panel = (int) (kPanelWidth * app.dpi);
    app.viewer.render(panel, 0, std::max(1, app.width - panel), app.height, dt);
    glViewport(0, 0, app.width, app.height);
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    pumpSelfTest(app);
    SwapBuffers(app.dc);
  }

  saveSettings(app);
  app.net.stop();
  stopWorkerProcess(app);
  ImGui_ImplOpenGL3_Shutdown();
  ImGui_ImplWin32_Shutdown();
  ImGui::DestroyContext();
  wglMakeCurrent(nullptr, nullptr);
  wglDeleteContext(app.glContext);
  ReleaseDC(app.window, app.dc);
  DestroyWindow(app.window);
  return 0;
}

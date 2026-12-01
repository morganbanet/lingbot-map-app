// Networking, on its own thread:
//
//   phone (browser) --HTTPS/WSS--> [ this ] --WebSocket--> worker (WSL)
//                                    |  ^
//                     events for the UI  poses + points
//
// Camera frames are relayed phone -> worker entirely on the network thread.
// The model is slower than the camera, but it tracks the camera from frame to
// frame, so frames are queued and all delivered in order: the map lags behind
// the phone instead of losing track.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "scan.h"

namespace net {

struct Config {
  std::string workerUrl = "ws://127.0.0.1:8765";
  std::string webDir;      // folder holding the capture page (index.html, capture.js)
  std::string dataDir;     // where the certificate is kept
  int port = 8443;         // HTTPS port for the phone; falls back to any free port
  int debugPort = -1;      // >= 0: also serve plain HTTP on 127.0.0.1 (0 = any port)
  std::string framesDir;   // image folder the capture page may replay (testing)
};

struct Hello {
  bool valid = false, mock = false;
  std::string backend, device;
  int width = 512, height = 288, prefix = 8, capacity = 1024;
};

/** Snapshot of the connection state for the UI. */
struct State {
  std::string phoneUrl, debugUrl, token;
  std::vector<std::string> addresses;
  int port = 0, debugPort = 0;
  bool phoneConnected = false, workerConnected = false;
  std::string workerState = "starting";  // starting, loading, idle, scanning, error
  std::string workerMessage;
  Hello hello;
  uint64_t framesFromPhone = 0, framesDropped = 0;
  size_t backlog = 0;             // camera frames waiting for the model
  bool draining = false;          // finishing those frames before stopping
  bool fileScan = false;          // the current scan reads files, not the phone
  uint64_t lastFrameMs = 0;       // internal clock value of the last camera frame
  double secondsSinceFrame = -1;  // -1 until a frame has arrived
  std::string lastError;  // most recent networking/TLS error, for diagnostics
};

/** The worker's answer to one camera frame. */
struct Result {
  int id = 0;
  std::string state;  // initialising, skipped, tracking, full, error, ignored
  bool keyframe = false;
  int keyframes = 0, pending = 0;
  bool hasPose = false, hasIntrinsics = false, hasUp = false;
  std::array<float, 16> pose{};
  std::array<float, 4> intrinsics{};
  std::array<float, 3> up{};
  double ms = 0;       // time the model took for this frame
  double quality = 0;  // mean depth confidence; near 1 means the model is guessing
  int done = 0, total = 0;  // progress through opened files (0 for live scans)
};

struct Event {
  enum Kind { kResult, kKeyframe } kind = kResult;
  Result result;
  scan::Keyframe keyframe;
};

class Net {
 public:
  Net();
  ~Net();
  bool start(const Config &config, std::string &error);
  void stop();

  // All of the following are safe to call from the UI thread.
  State state();
  std::vector<Event> drain();
  /** Latest camera frame (JPEG) if a new one arrived since the last call. */
  bool takePreview(std::string &jpeg);
  /**
   * Begin a scan. If `recordDir` is not empty, every camera frame is also saved
   * there. `captureWidth` is the frame width the phone is asked to send.
   */
  void startScan(const scan::json &options, const std::string &recordDir = {},
                 int captureWidth = 640);
  /**
   * End the scan. With `finishQueue`, frames already received are processed
   * first; without it they are discarded and the scan ends at once.
   */
  void stopScan(bool finishQueue = true);
  /**
   * Scan video and image files instead of the phone. `paths` must be readable
   * by the worker (inside WSL: /mnt/c/...). `videoFps` is how many frames per
   * second of footage to take from videos.
   */
  void startFiles(const scan::json &options, const std::vector<std::string> &paths,
                  double videoFps);
  /** Feed a framed camera frame as if the phone had sent it (testing/replay). */
  void injectFrame(std::string message);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** Parse a worker `result` message. Exposed for tests. */
Result parseResult(const scan::json &message);

}  // namespace net

#include "net.h"

#include "common.h"
#include "platform.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include "mongoose.h"

namespace net {

using scan::json;

namespace {

const size_t kMaxFrameBytes = 4u << 20;
// About ten minutes of camera frames (roughly 200 MB) may wait for the model.
const size_t kMaxQueuedFrames = 3000;
const uint64_t kReconnectMs = 2000;
// Model start-up and the first frames (GPU kernels compile on first use) are slow.
const uint64_t kResultTimeoutMs = 180000;
const uint64_t kPreviewIntervalMs = 300;

template <size_t N>
bool readFloats(const json &value, std::array<float, N> &out) {
  if (!value.is_array() || value.size() != N) return false;
  for (size_t i = 0; i < N; i++) {
    if (!value[i].is_number()) return false;
    out[i] = value[i].get<float>();
  }
  return true;
}

std::string getString(const json &object, const char *key, const std::string &fallback = {}) {
  auto found = object.find(key);
  return found != object.end() && found->is_string() ? found->get<std::string>() : fallback;
}

int getInt(const json &object, const char *key, int fallback) {
  auto found = object.find(key);
  return found != object.end() && found->is_number() ? found->get<int>() : fallback;
}

bool getBool(const json &object, const char *key) {
  auto found = object.find(key);
  return found != object.end() && found->is_boolean() && found->get<bool>();
}

}  // namespace

Result parseResult(const json &message) {
  Result result;
  result.id = getInt(message, "id", 0);
  result.state = getString(message, "state");
  result.keyframe = getBool(message, "keyframe");
  result.keyframes = getInt(message, "keyframes", 0);
  result.pending = getInt(message, "pending", 0);
  if (message.contains("pose")) result.hasPose = readFloats(message["pose"], result.pose);
  if (message.contains("intrinsics")) {
    result.hasIntrinsics = readFloats(message["intrinsics"], result.intrinsics);
  }
  if (message.contains("up")) result.hasUp = readFloats(message["up"], result.up);
  result.done = getInt(message, "done", 0);
  result.total = getInt(message, "total", 0);
  auto quality = message.find("quality");
  if (quality != message.end() && quality->is_number()) result.quality = quality->get<double>();
  auto ms = message.find("ms");
  if (ms != message.end() && ms->is_number()) result.ms = ms->get<double>();
  return result;
}

struct Net::Impl {
  Config config;
  mg_mgr mgr{};
  std::thread thread;
  std::atomic<bool> quit{false};
  bool started = false;

  platform::Certificate certificate;
  std::string token;

  // Network-thread state.
  mg_connection *phone = nullptr;
  mg_connection *worker = nullptr;
  bool workerOpen = false;
  bool scanning = false;
  bool awaitingResult = false;
  std::deque<std::string> queue;  // camera frames waiting for the worker, oldest first
  bool draining = false;          // finishing the queue before stopping
  bool fileScan = false;          // the worker is reading files; phone frames are not used
  int captureWidth = 640;         // frame width the phone is asked to send
  std::string recordDir;          // save incoming frames here while scanning
  unsigned recordIndex = 0;
  uint64_t resultDeadline = 0;
  uint64_t nextConnect = 0;
  uint64_t lastPreview = 0;
  std::vector<std::string> debugFrames;
  bool debugFramesListed = false;
  std::string logLine;

  // Shared with the UI thread.
  std::mutex mutex;
  State shared;
  std::vector<Event> events;
  std::string preview;
  bool previewFresh = false;
  std::deque<std::function<void()>> commands;

  // -- helpers (network thread) ---------------------------------------------

  template <typename F>
  void update(F &&change) {
    std::lock_guard<std::mutex> lock(mutex);
    change(shared);
  }

  void notifyPhone(const json &message) {
    if (!phone) return;
    std::string text = message.dump();
    mg_ws_send(phone, text.data(), text.size(), WEBSOCKET_OP_TEXT);
  }

  void notifyPhoneStatus() {
    State copy;
    {
      std::lock_guard<std::mutex> lock(mutex);
      copy = shared;
    }
    notifyPhone({{"type", "status"},
                 {"worker", copy.workerConnected ? copy.workerState : "offline"},
                 {"message", copy.workerMessage},
                 {"capture", captureWidth}});
  }

  bool authorised(mg_http_message *hm) {
    char supplied[64] = "";
    int length = mg_http_get_var(&hm->query, "t", supplied, sizeof(supplied));
    if (length != (int) token.size()) return false;
    unsigned char difference = 0;
    for (int i = 0; i < length; i++) difference |= (unsigned char) (supplied[i] ^ token[i]);
    return difference == 0;
  }

  static void reply(mg_connection *c, int status, const char *type, const std::string &body) {
    const char *reason = status == 200 ? "OK" : status == 403 ? "Forbidden" :
                         status == 404 ? "Not Found" : status == 405 ? "Method Not Allowed" : "Error";
    mg_printf(c,
              "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %lu\r\n"
              "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n\r\n",
              status, reason, type, (unsigned long) body.size());
    mg_send(c, body.data(), body.size());
    c->pfn_data = nullptr;  // response complete (as mg_http_reply does)
  }

  void serveFile(mg_connection *c, const std::string &name, const char *type) {
    std::string body;
    if (readFile(config.webDir + "\\" + name, body)) reply(c, 200, type, body);
    else reply(c, 500, "text/plain", "Missing file: " + name);
  }

  /** `/debug/frames` reports how many images there are; `/debug/frames/<n>` returns one. */
  void serveDebugFrame(mg_connection *c, mg_http_message *hm) {
    if (!debugFramesListed) {
      debugFramesListed = true;
      WIN32_FIND_DATAW found;
      HANDLE handle = FindFirstFileW(widen(config.framesDir + "\\*").c_str(), &found);
      if (handle != INVALID_HANDLE_VALUE) {
        do {
          std::string name = narrow(found.cFileName);
          std::string lower = name;
          std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
          auto ends = [&](const char *suffix) {
            size_t n = strlen(suffix);
            return lower.size() > n && lower.compare(lower.size() - n, n, suffix) == 0;
          };
          if (ends(".png") || ends(".jpg") || ends(".jpeg")) debugFrames.push_back(name);
        } while (FindNextFileW(handle, &found));
        FindClose(handle);
      }
      std::sort(debugFrames.begin(), debugFrames.end());
    }
    std::string uri(hm->uri.buf, hm->uri.len);
    const std::string prefix = "/debug/frames/";
    if (uri == "/debug/frames") {
      return reply(c, 200, "application/json", json{{"count", debugFrames.size()}}.dump());
    }
    std::string digits = uri.substr(prefix.size());
    if (digits.empty() || digits.size() > 9 ||
        digits.find_first_not_of("0123456789") != std::string::npos) {
      return reply(c, 404, "text/plain", "No such frame");
    }
    size_t index = (size_t) atoi(digits.c_str());
    std::string body;
    if (index >= debugFrames.size() ||
        !readFile(config.framesDir + "\\" + debugFrames[index], body)) {
      return reply(c, 404, "text/plain", "No such frame");
    }
    const std::string &name = debugFrames[index];
    bool png = name.size() > 4 && _stricmp(name.c_str() + name.size() - 4, ".png") == 0;
    reply(c, 200, png ? "image/png" : "image/jpeg", body);
  }

  void onHttp(mg_connection *c, mg_http_message *hm) {
    std::string uri(hm->uri.buf, hm->uri.len);
    if (uri == "/ws") {
      if (!authorised(hm)) return reply(c, 403, "text/plain", "Forbidden");
      mg_ws_upgrade(c, hm, nullptr);
      return;
    }
    if (mg_strcmp(hm->method, mg_str("GET")) != 0) return reply(c, 405, "text/plain", "");
    if (uri == "/") {
      // The page itself needs the pairing token; its script is harmless without one.
      if (!authorised(hm)) {
        return reply(c, 403, "text/plain", "Scan the QR code shown in Phone Mapper on your PC.");
      }
      return serveFile(c, "index.html", "text/html; charset=utf-8");
    }
    if (uri == "/capture.js") return serveFile(c, "capture.js", "text/javascript; charset=utf-8");
    if (!config.framesDir.empty() && uri.rfind("/debug/frames", 0) == 0) {
      if (!authorised(hm)) return reply(c, 403, "text/plain", "Forbidden");
      return serveDebugFrame(c, hm);
    }
    reply(c, 404, "text/plain", "Not found");
  }

  // -- phone ----------------------------------------------------------------

  static void phoneHandler(mg_connection *c, int ev, void *ev_data) {
    auto *self = static_cast<Impl *>(c->fn_data);
    if (ev == MG_EV_ACCEPT) {
      if (c->is_tls) {
        mg_tls_opts opts{};
        opts.cert = mg_str_n(self->certificate.certPem.data(), self->certificate.certPem.size());
        opts.key = mg_str_n(self->certificate.keyPem.data(), self->certificate.keyPem.size());
        mg_tls_init(c, &opts);
      }
    } else if (ev == MG_EV_HTTP_MSG) {
      self->onHttp(c, static_cast<mg_http_message *>(ev_data));
    } else if (ev == MG_EV_WS_OPEN) {
      // One camera at a time: a newly paired phone replaces the previous one.
      if (self->phone && self->phone != c) self->phone->is_closing = 1;
      self->phone = c;
      self->update([](State &s) { s.phoneConnected = true; });
      self->notifyPhoneStatus();
    } else if (ev == MG_EV_WS_MSG) {
      auto *message = static_cast<mg_ws_message *>(ev_data);
      if (c == self->phone && (message->flags & 15) == WEBSOCKET_OP_BINARY) {
        self->onFrame(std::string(message->data.buf, message->data.len));
      }
    } else if (ev == MG_EV_CLOSE) {
      if (c == self->phone) {
        self->phone = nullptr;
        self->update([](State &s) { s.phoneConnected = false; });
      }
    }
  }

  void onFrame(std::string message) {
    if (message.size() > kMaxFrameBytes) return;
    update([](State &s) { s.framesFromPhone++; });
    uint64_t now = mg_millis();
    if (now - lastPreview >= kPreviewIntervalMs) {
      try {
        json header;
        std::string_view payload;
        scan::unpack(message, header, payload);
        std::lock_guard<std::mutex> lock(mutex);
        preview.assign(payload.data(), payload.size());
        previewFresh = true;
        lastPreview = now;
      } catch (const std::exception &) {
        // A malformed frame is simply not previewed; the worker rejects it too.
      }
    }
    update([&](State &s) { s.lastFrameMs = now; });
    if (!scanning || draining || fileScan) return;
    if (!recordDir.empty()) record(message);
    if (queue.size() >= kMaxQueuedFrames) {
      // Far behind: refuse new frames rather than break the sequence mid-way.
      update([](State &s) { s.framesDropped++; });
      return;
    }
    queue.push_back(std::move(message));
    publishBacklog();
    pump();
  }

  /** Save a camera frame's image as recordDir\000123.jpg (troubleshooting). */
  void record(const std::string &message) {
    try {
      json header;
      std::string_view payload;
      scan::unpack(message, header, payload);
      char name[32];
      snprintf(name, sizeof(name), "\\%06u.jpg", recordIndex++);
      writeFile(recordDir + name, payload.data(), payload.size());
    } catch (const std::exception &) {
    }
  }

  void publishBacklog() {
    size_t backlog = queue.size();
    bool isDraining = draining, isFileScan = fileScan;
    update([&](State &s) {
      s.backlog = backlog;
      s.draining = isDraining;
      s.fileScan = isFileScan;
    });
  }

  // -- worker ---------------------------------------------------------------

  /**
   * Send the oldest waiting frame once the worker has answered the previous
   * one. Every frame is delivered, in order: the model tracks the camera from
   * frame to frame, so skipping ahead while it is busy loses the thread.
   */
  void pump() {
    if (!workerOpen || !scanning || awaitingResult) return;
    if (queue.empty()) {
      if (draining) {
        draining = false;
        sendWorker({{"type", "stop"}});
        publishBacklog();
      }
      return;
    }
    mg_ws_send(worker, queue.front().data(), queue.front().size(), WEBSOCKET_OP_BINARY);
    queue.pop_front();
    awaitingResult = true;
    resultDeadline = mg_millis() + kResultTimeoutMs;
    publishBacklog();
  }

  void sendWorker(const json &message) {
    if (!workerOpen) return;
    std::string text = message.dump();
    mg_ws_send(worker, text.data(), text.size(), WEBSOCKET_OP_TEXT);
  }

  void onWorkerText(const json &message) {
    std::string type = getString(message, "type");
    if (type == "result") {
      awaitingResult = false;
      Result result = parseResult(message);
      {
        std::lock_guard<std::mutex> lock(mutex);
        Event event;
        event.kind = Event::kResult;
        event.result = result;
        events.push_back(std::move(event));
      }
      Hello hello;
      update([&](State &s) { hello = s.hello; });
      notifyPhone({{"type", "result"},
                   {"state", result.state},
                   {"keyframes", result.keyframes},
                   {"pending", result.pending},
                   {"prefix", hello.prefix},
                   {"capacity", hello.capacity},
                   {"backlog", queue.size()}});
      pump();
    } else if (type == "status") {
      std::string workerState = getString(message, "state", "idle");
      scanning = workerState == "scanning";
      // The worker says whether it is reading files; phone frames are unused then.
      fileScan = scanning && getString(message, "source") == "files";
      if (!scanning) {
        queue.clear();
        draining = false;
        awaitingResult = false;
      }
      publishBacklog();
      update([&](State &s) {
        s.workerState = workerState;
        s.workerMessage = getString(message, "message");
      });
      notifyPhoneStatus();
      pump();
    } else if (type == "hello") {
      Hello hello;
      hello.valid = true;
      hello.mock = getBool(message, "mock");
      hello.backend = getString(message, "backend");
      hello.device = getString(message, "device");
      hello.width = getInt(message, "width", 512);
      hello.height = getInt(message, "height", 288);
      hello.prefix = getInt(message, "prefix", 8);
      hello.capacity = getInt(message, "capacity", 1024);
      update([&](State &s) { s.hello = hello; });
    }
  }

  static void workerHandler(mg_connection *c, int ev, void *ev_data) {
    auto *self = static_cast<Impl *>(c->fn_data);
    if (c != self->worker) return;
    if (ev == MG_EV_WS_OPEN) {
      self->workerOpen = true;
      self->update([](State &s) { s.workerConnected = true; });
      self->notifyPhoneStatus();
    } else if (ev == MG_EV_WS_MSG) {
      auto *message = static_cast<mg_ws_message *>(ev_data);
      std::string_view data(message->data.buf, message->data.len);
      int op = message->flags & 15;
      try {
        if (op == WEBSOCKET_OP_TEXT) {
          json parsed = json::parse(data.begin(), data.end(), nullptr, false);
          if (parsed.is_object()) self->onWorkerText(parsed);
        } else if (op == WEBSOCKET_OP_BINARY) {
          json header;
          std::string_view payload;
          scan::unpack(data, header, payload);
          if (getString(header, "type") == "preview") {
            // The frame the worker is processing from a file, shown like the phone's.
            std::lock_guard<std::mutex> lock(self->mutex);
            self->preview.assign(payload.data(), payload.size());
            self->previewFresh = true;
          } else {
            Event event;
            event.kind = Event::kKeyframe;
            event.keyframe = scan::decodePoints(data);
            std::lock_guard<std::mutex> lock(self->mutex);
            self->events.push_back(std::move(event));
          }
        }
      } catch (const std::exception &error) {
        self->update([&](State &s) { s.lastError = std::string("bad worker message: ") + error.what(); });
      }
    } else if (ev == MG_EV_CLOSE) {
      self->worker = nullptr;
      self->workerOpen = false;
      self->scanning = false;
      self->awaitingResult = false;
      self->queue.clear();
      self->draining = false;
      self->fileScan = false;
      self->publishBacklog();
      self->nextConnect = mg_millis() + kReconnectMs;
      self->update([](State &s) {
        s.workerConnected = false;
        if (s.workerState != "error") s.workerState = "starting";
      });
      self->notifyPhoneStatus();
    }
  }

  void connectWorker() {
    worker = mg_ws_connect(&mgr, config.workerUrl.c_str(), workerHandler, this, nullptr);
    if (!worker) nextConnect = mg_millis() + kReconnectMs;
  }

  // -- thread ---------------------------------------------------------------

  void run() {
    while (!quit) {
      mg_mgr_poll(&mgr, 5);
      std::deque<std::function<void()>> pending;
      {
        std::lock_guard<std::mutex> lock(mutex);
        pending.swap(commands);
      }
      for (auto &command : pending) command();
      uint64_t now = mg_millis();
      if (!worker && now >= nextConnect) connectWorker();
      if (awaitingResult && now > resultDeadline && worker) {
        // The worker never answered; drop the connection and start over.
        worker->is_closing = 1;
      }
    }
  }

  void post(std::function<void()> command) {
    std::lock_guard<std::mutex> lock(mutex);
    commands.push_back(std::move(command));
  }

  static void logSink(char ch, void *param) {
    auto *self = static_cast<Impl *>(param);
    if (ch == '\n') {
      if (!self->logLine.empty()) {
        std::string line = self->logLine;
        self->update([&](State &s) { s.lastError = line; });
        OutputDebugStringA((line + "\n").c_str());
      }
      self->logLine.clear();
    } else if (ch != '\r' && self->logLine.size() < 400) {
      self->logLine += ch;
    }
  }

  static int listeningPort(mg_connection *listener) { return mg_ntohs(listener->loc.port); }

  mg_connection *listen(const char *scheme, const char *host, int port) {
    std::string url = std::string(scheme) + "://" + host + ":" + std::to_string(port);
    mg_connection *listener = mg_http_listen(&mgr, url.c_str(), phoneHandler, this);
    if (!listener && port != 0) {
      // Fall back to any free port if the preferred one is taken.
      url = std::string(scheme) + "://" + host + ":0";
      listener = mg_http_listen(&mgr, url.c_str(), phoneHandler, this);
    }
    return listener;
  }
};

Net::Net() : impl_(new Impl) {}

Net::~Net() { stop(); }

bool Net::start(const Config &config, std::string &error) {
  Impl &impl = *impl_;
  impl.config = config;
  impl.token = platform::randomToken(16);

  std::vector<std::string> addresses =
      platform::rankAddresses(platform::listAdapters(), platform::defaultRouteAddress());
  if (!platform::loadOrCreateCertificate(config.dataDir, addresses, impl.certificate, error)) {
    error = "Could not create the certificate for the phone link: " + error;
    return false;
  }

  mg_log_set(MG_LL_ERROR);
  mg_log_set_fn(Impl::logSink, &impl);
  mg_mgr_init(&impl.mgr);

  mg_connection *secure = impl.listen("https", "0.0.0.0", config.port);
  if (!secure) {
    error = "Could not open a network port for the phone link.";
    mg_mgr_free(&impl.mgr);
    return false;
  }
  int port = Impl::listeningPort(secure);
  int debugPort = 0;
  if (config.debugPort >= 0) {
    // Local-only plain HTTP copy of the page for automated testing: localhost
    // counts as a secure origin, so no certificate prompt gets in the way.
    mg_connection *plain = impl.listen("http", "127.0.0.1", config.debugPort);
    if (plain) debugPort = Impl::listeningPort(plain);
  }

  impl.update([&](State &s) {
    s.addresses = addresses;
    s.port = port;
    s.debugPort = debugPort;
    s.token = impl.token;
    std::string host = addresses.empty() ? "127.0.0.1" : addresses[0];
    s.phoneUrl = "https://" + host + ":" + std::to_string(port) + "/?t=" + impl.token;
    if (debugPort) {
      s.debugUrl = "http://127.0.0.1:" + std::to_string(debugPort) + "/?t=" + impl.token;
    }
  });

  impl.quit = false;
  impl.started = true;
  impl.thread = std::thread([&impl] { impl.run(); });
  return true;
}

void Net::stop() {
  Impl &impl = *impl_;
  if (!impl.started) return;
  impl.quit = true;
  if (impl.thread.joinable()) impl.thread.join();
  mg_mgr_free(&impl.mgr);
  impl.started = false;
}

State Net::state() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  State copy = impl_->shared;
  if (copy.lastFrameMs) copy.secondsSinceFrame = (double) (mg_millis() - copy.lastFrameMs) / 1000.0;
  return copy;
}

std::vector<Event> Net::drain() {
  std::vector<Event> out;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  out.swap(impl_->events);
  return out;
}

bool Net::takePreview(std::string &jpeg) {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  if (!impl_->previewFresh) return false;
  jpeg = impl_->preview;
  impl_->previewFresh = false;
  return true;
}

void Net::startScan(const json &options, const std::string &recordDir, int captureWidth) {
  Impl *impl = impl_.get();
  impl->post([impl, options, recordDir, captureWidth] {
    impl->captureWidth = captureWidth;
    impl->notifyPhoneStatus();
    impl->queue.clear();
    impl->draining = false;
    impl->fileScan = false;
    impl->recordDir = recordDir;
    impl->recordIndex = 0;
    if (!recordDir.empty()) {
      // Start each recording from an empty folder.
      CreateDirectoryW(widen(recordDir).c_str(), nullptr);
      WIN32_FIND_DATAW found;
      HANDLE handle = FindFirstFileW(widen(recordDir + "\\*.jpg").c_str(), &found);
      if (handle != INVALID_HANDLE_VALUE) {
        do {
          DeleteFileW((widen(recordDir) + L"\\" + found.cFileName).c_str());
        } while (FindNextFileW(handle, &found));
        FindClose(handle);
      }
    }
    impl->update([](State &s) { s.framesDropped = 0; });
    impl->publishBacklog();
    impl->sendWorker({{"type", "start"}, {"options", options}});
  });
}

void Net::stopScan(bool finishQueue) {
  Impl *impl = impl_.get();
  impl->post([impl, finishQueue] {
    if (finishQueue && impl->scanning && !impl->fileScan &&
        (!impl->queue.empty() || impl->awaitingResult)) {
      // Stop taking new frames; pump() sends "stop" once the queue is empty.
      impl->draining = true;
      impl->publishBacklog();
      return;
    }
    impl->queue.clear();
    impl->draining = false;
    impl->publishBacklog();
    impl->sendWorker({{"type", "stop"}});
  });
}

void Net::startFiles(const json &options, const std::vector<std::string> &paths,
                     double videoFps) {
  Impl *impl = impl_.get();
  impl->post([impl, options, paths, videoFps] {
    impl->queue.clear();
    impl->draining = false;
    impl->recordDir.clear();
    impl->update([](State &s) { s.framesDropped = 0; });
    impl->publishBacklog();
    impl->sendWorker({{"type", "start_files"},
                      {"options", options},
                      {"paths", paths},
                      {"video_fps", videoFps}});
  });
}

void Net::injectFrame(std::string message) {
  Impl *impl = impl_.get();
  impl->post([impl, message = std::move(message)]() mutable { impl->onFrame(std::move(message)); });
}

}  // namespace net

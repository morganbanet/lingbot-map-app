// Windows-specific services: network addresses, the self-signed certificate
// for the phone link, file dialogs, and the worker process inside WSL.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace platform {

struct Adapter {
  std::string name;     // friendly name, e.g. "WiFi"
  std::string address;  // dotted IPv4
};

/**
 * Order addresses so the one a phone on the same Wi-Fi can reach comes first:
 * `routed` (the default-route address) if present, then private-range
 * addresses on real adapters, then virtual adapters (WSL, Hyper-V, VPNs).
 * Link-local addresses are dropped.
 */
std::vector<std::string> rankAddresses(const std::vector<Adapter> &adapters,
                                       const std::string &routed);

/** IPv4 addresses of adapters that are up (no loopback). */
std::vector<Adapter> listAdapters();

/** The local address Windows would use to reach the internet, or "" if offline. */
std::string defaultRouteAddress();

struct Certificate {
  std::string certPem;  // X.509, ECDSA P-256
  std::string keyPem;   // SEC1 "EC PRIVATE KEY"
};

/**
 * Create a self-signed certificate valid for `days`, naming `localhost` and
 * every address in `addresses` as subject alternative names.
 */
bool createCertificate(const std::vector<std::string> &addresses, int days,
                       Certificate &out, std::string &error);

/**
 * Load the certificate saved in `directory`, or create and save a new one if
 * none exists, it is about to expire, or the PC's addresses have changed.
 * Keeping it stable means the phone only has to accept it once.
 */
bool loadOrCreateCertificate(const std::string &directory,
                             const std::vector<std::string> &addresses,
                             Certificate &out, std::string &error);

/**
 * Where the worker, inside WSL, finds a Windows path: `C:\Users\me\app` becomes
 * `/mnt/c/Users/me/app`, and a path inside the worker's own distro
 * (`\\wsl.localhost\<distro>\home\x`) becomes `/home/x`. Returns "" for anything
 * else, such as a network share, which the worker cannot reach.
 */
std::string toWslPath(const std::string &windowsPath, const std::string &distro = "Ubuntu-24.04");

/** Random URL-safe token of `length` characters. */
std::string randomToken(size_t length);

std::string appDataDir();     // %APPDATA%\PhoneMapper (created)
std::string executableDir();  // folder containing the .exe

/** Native dialogs; return "" if cancelled. `filter` like L"Scan\0*.pmscan\0". */
std::string saveDialog(void *owner, const wchar_t *filter, const wchar_t *extension,
                       const std::string &defaultName);
std::string openDialog(void *owner, const wchar_t *filter);
/** Like openDialog, but several files may be chosen. Returns full paths. */
std::vector<std::string> openDialogMulti(void *owner, const wchar_t *filter);

/** A child process whose combined output is delivered line by line. */
class Process {
 public:
  ~Process();
  /** `onLine` is called from a background thread. */
  bool start(const std::wstring &commandLine, std::function<void(const std::string &)> onLine,
             std::string &error);
  bool running();
  int exitCode();
  void stop();

 private:
  void *process_ = nullptr;
  void *job_ = nullptr;
  void *thread_ = nullptr;
  void *readPipe_ = nullptr;
  std::function<void(const std::string &)> onLine_;
  static unsigned long __stdcall readerThread(void *self);
};

/** Run a command to completion without a window, ignoring its output. */
void runDetached(const std::wstring &commandLine);

}  // namespace platform

#include "platform.h"

#include "common.h"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <iphlpapi.h>
#include <bcrypt.h>
#include <ncrypt.h>
#include <wincrypt.h>
#include <commdlg.h>
#include <shlobj.h>

#include <algorithm>
#include <ctime>

#include "json.hpp"

namespace platform {

// ---------------------------------------------------------------------------
// Network addresses

static bool startsWith(const std::string &text, const char *prefix) {
  return text.rfind(prefix, 0) == 0;
}

static bool isPrivate(const std::string &address) {
  if (startsWith(address, "192.168.") || startsWith(address, "10.")) return true;
  if (!startsWith(address, "172.")) return false;
  int second = atoi(address.c_str() + 4);
  return second >= 16 && second <= 31;
}

static bool isVirtual(const std::string &name) {
  static const char *markers[] = {"vEthernet", "WSL",     "Hyper-V",   "Docker",   "VirtualBox",
                                  "VMware",    "Loopback", "Tailscale", "ZeroTier", "Bluetooth"};
  for (const char *marker : markers) {
    if (name.find(marker) != std::string::npos) return true;
  }
  return false;
}

std::vector<std::string> rankAddresses(const std::vector<Adapter> &adapters,
                                       const std::string &routed) {
  struct Scored {
    int score;
    std::string address;
  };
  std::vector<Scored> scored;
  for (const Adapter &adapter : adapters) {
    if (startsWith(adapter.address, "169.254.") || startsWith(adapter.address, "127.")) continue;
    int score = (isVirtual(adapter.name) ? 0 : 2) + (isPrivate(adapter.address) ? 1 : 0);
    if (!routed.empty() && adapter.address == routed) score += 10;
    scored.push_back({score, adapter.address});
  }
  std::stable_sort(scored.begin(), scored.end(),
                   [](const Scored &a, const Scored &b) { return a.score > b.score; });
  std::vector<std::string> out;
  for (const Scored &entry : scored) {
    if (std::find(out.begin(), out.end(), entry.address) == out.end()) out.push_back(entry.address);
  }
  return out;
}

std::vector<Adapter> listAdapters() {
  std::vector<Adapter> out;
  ULONG size = 32 * 1024;
  std::vector<unsigned char> buffer(size);
  ULONG flags = GAA_FLAG_SKIP_ANYCAST | GAA_FLAG_SKIP_MULTICAST | GAA_FLAG_SKIP_DNS_SERVER;
  auto *first = reinterpret_cast<IP_ADAPTER_ADDRESSES *>(buffer.data());
  ULONG result = GetAdaptersAddresses(AF_INET, flags, nullptr, first, &size);
  if (result == ERROR_BUFFER_OVERFLOW) {
    buffer.resize(size);
    first = reinterpret_cast<IP_ADAPTER_ADDRESSES *>(buffer.data());
    result = GetAdaptersAddresses(AF_INET, flags, nullptr, first, &size);
  }
  if (result != NO_ERROR) return out;
  for (auto *adapter = first; adapter; adapter = adapter->Next) {
    if (adapter->OperStatus != IfOperStatusUp) continue;
    if (adapter->IfType == IF_TYPE_SOFTWARE_LOOPBACK) continue;
    for (auto *unicast = adapter->FirstUnicastAddress; unicast; unicast = unicast->Next) {
      auto *in = reinterpret_cast<sockaddr_in *>(unicast->Address.lpSockaddr);
      char text[INET_ADDRSTRLEN] = "";
      if (!inet_ntop(AF_INET, &in->sin_addr, text, sizeof(text))) continue;
      out.push_back({narrow(adapter->FriendlyName), text});
    }
  }
  return out;
}

std::string defaultRouteAddress() {
  // Connecting a UDP socket only consults the routing table; nothing is sent.
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return {};
  std::string out;
  SOCKET sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
  if (sock != INVALID_SOCKET) {
    sockaddr_in remote{};
    remote.sin_family = AF_INET;
    remote.sin_port = htons(53);
    inet_pton(AF_INET, "192.0.2.1", &remote.sin_addr);
    sockaddr_in local{};
    int length = sizeof(local);
    if (connect(sock, (sockaddr *) &remote, sizeof(remote)) == 0 &&
        getsockname(sock, (sockaddr *) &local, &length) == 0) {
      char text[INET_ADDRSTRLEN] = "";
      if (inet_ntop(AF_INET, &local.sin_addr, text, sizeof(text))) out = text;
    }
    closesocket(sock);
  }
  WSACleanup();
  return out == "0.0.0.0" ? std::string() : out;
}

// ---------------------------------------------------------------------------
// Certificate

static std::string toPem(const char *label, const unsigned char *der, size_t size) {
  DWORD length = 0;
  CryptBinaryToStringA(der, (DWORD) size, CRYPT_STRING_BASE64, nullptr, &length);
  std::string base64(length, '\0');
  CryptBinaryToStringA(der, (DWORD) size, CRYPT_STRING_BASE64, base64.data(), &length);
  base64.resize(length);
  return std::string("-----BEGIN ") + label + "-----\r\n" + base64 + "-----END " + label +
         "-----\r\n";
}

bool createCertificate(const std::vector<std::string> &addresses, int days, Certificate &out,
                       std::string &error) {
  NCRYPT_PROV_HANDLE provider = 0;
  NCRYPT_KEY_HANDLE key = 0;
  PCCERT_CONTEXT certificate = nullptr;
  unsigned char *sanEncoded = nullptr;
  bool ok = false;
  auto fail = [&](const char *what, unsigned long code) {
    char text[160];
    snprintf(text, sizeof(text), "%s failed (0x%08lx)", what, code);
    error = text;
  };

  do {
    // An in-memory (never persisted) ECDSA P-256 key that we are allowed to export.
    SECURITY_STATUS status = NCryptOpenStorageProvider(&provider, MS_KEY_STORAGE_PROVIDER, 0);
    if (status != ERROR_SUCCESS) { fail("NCryptOpenStorageProvider", status); break; }
    status = NCryptCreatePersistedKey(provider, &key, BCRYPT_ECDSA_P256_ALGORITHM, nullptr, 0, 0);
    if (status != ERROR_SUCCESS) { fail("NCryptCreatePersistedKey", status); break; }
    DWORD policy = NCRYPT_ALLOW_EXPORT_FLAG | NCRYPT_ALLOW_PLAINTEXT_EXPORT_FLAG;
    status = NCryptSetProperty(key, NCRYPT_EXPORT_POLICY_PROPERTY, (PBYTE) &policy,
                               sizeof(policy), 0);
    if (status != ERROR_SUCCESS) { fail("NCryptSetProperty", status); break; }
    status = NCryptFinalizeKey(key, 0);
    if (status != ERROR_SUCCESS) { fail("NCryptFinalizeKey", status); break; }

    unsigned char subject[256];
    DWORD subjectSize = sizeof(subject);
    if (!CertStrToNameW(X509_ASN_ENCODING, L"CN=Phone Mapper", CERT_X500_NAME_STR, nullptr,
                        subject, &subjectSize, nullptr)) {
      fail("CertStrToName", GetLastError());
      break;
    }
    CERT_NAME_BLOB subjectBlob = {subjectSize, subject};

    // Browsers match the address in the URL against the subject alternative names.
    std::vector<CERT_ALT_NAME_ENTRY> entries;
    std::vector<in_addr> binary(addresses.size());
    CERT_ALT_NAME_ENTRY dns{};
    dns.dwAltNameChoice = CERT_ALT_NAME_DNS_NAME;
    dns.pwszDNSName = const_cast<LPWSTR>(L"localhost");
    entries.push_back(dns);
    for (size_t i = 0; i < addresses.size(); i++) {
      if (inet_pton(AF_INET, addresses[i].c_str(), &binary[i]) != 1) continue;
      CERT_ALT_NAME_ENTRY entry{};
      entry.dwAltNameChoice = CERT_ALT_NAME_IP_ADDRESS;
      entry.IPAddress.cbData = 4;
      entry.IPAddress.pbData = reinterpret_cast<BYTE *>(&binary[i]);
      entries.push_back(entry);
    }
    CERT_ALT_NAME_INFO san = {(DWORD) entries.size(), entries.data()};
    DWORD sanSize = 0;
    if (!CryptEncodeObjectEx(X509_ASN_ENCODING, X509_ALTERNATE_NAME, &san,
                             CRYPT_ENCODE_ALLOC_FLAG, nullptr, &sanEncoded, &sanSize)) {
      fail("CryptEncodeObjectEx", GetLastError());
      break;
    }
    CERT_EXTENSION extension = {const_cast<LPSTR>(szOID_SUBJECT_ALT_NAME2), FALSE,
                                {sanSize, sanEncoded}};
    CERT_EXTENSIONS extensions = {1, &extension};

    CRYPT_ALGORITHM_IDENTIFIER algorithm{};
    algorithm.pszObjId = const_cast<LPSTR>(szOID_ECDSA_SHA256);
    SYSTEMTIME start, end;
    GetSystemTime(&start);
    FILETIME endFile;
    SystemTimeToFileTime(&start, &endFile);
    ULARGE_INTEGER ticks = {{endFile.dwLowDateTime, endFile.dwHighDateTime}};
    ticks.QuadPart += (ULONGLONG) days * 24 * 3600 * 10000000ULL;
    endFile.dwLowDateTime = ticks.LowPart;
    endFile.dwHighDateTime = ticks.HighPart;
    FileTimeToSystemTime(&endFile, &end);

    // NO_KEY_INFO: the key lives only in memory, so the certificate must not try
    // to record where in a key store it could be found.
    certificate = CertCreateSelfSignCertificate(key, &subjectBlob,
                                                CERT_CREATE_SELFSIGN_NO_KEY_INFO, nullptr,
                                                &algorithm, &start, &end, &extensions);
    if (!certificate) { fail("CertCreateSelfSignCertificate", GetLastError()); break; }

    // Private key as BCRYPT_ECCKEY_BLOB: header, then X, Y and d (32 bytes each).
    unsigned char blob[sizeof(BCRYPT_ECCKEY_BLOB) + 96];
    DWORD blobSize = 0;
    status = NCryptExportKey(key, 0, BCRYPT_ECCPRIVATE_BLOB, nullptr, blob, sizeof(blob),
                             &blobSize, 0);
    if (status != ERROR_SUCCESS || blobSize != sizeof(blob)) { fail("NCryptExportKey", status); break; }
    const unsigned char *x = blob + sizeof(BCRYPT_ECCKEY_BLOB);
    const unsigned char *d = x + 64;

    // RFC 5915 ECPrivateKey for prime256v1, which has a fixed layout.
    std::vector<unsigned char> sec1 = {0x30, 0x77, 0x02, 0x01, 0x01, 0x04, 0x20};
    sec1.insert(sec1.end(), d, d + 32);
    const unsigned char curve[] = {0xa0, 0x0a, 0x06, 0x08, 0x2a, 0x86,
                                   0x48, 0xce, 0x3d, 0x03, 0x01, 0x07};
    sec1.insert(sec1.end(), curve, curve + sizeof(curve));
    const unsigned char point[] = {0xa1, 0x44, 0x03, 0x42, 0x00, 0x04};
    sec1.insert(sec1.end(), point, point + sizeof(point));
    sec1.insert(sec1.end(), x, x + 64);
    SecureZeroMemory(blob, sizeof(blob));

    out.certPem = toPem("CERTIFICATE", certificate->pbCertEncoded, certificate->cbCertEncoded);
    out.keyPem = toPem("EC PRIVATE KEY", sec1.data(), sec1.size());
    SecureZeroMemory(sec1.data(), sec1.size());
    ok = true;
  } while (false);

  if (sanEncoded) LocalFree(sanEncoded);
  if (certificate) CertFreeCertificateContext(certificate);
  if (key) NCryptDeleteKey(key, 0);  // also frees the handle
  if (provider) NCryptFreeObject(provider);
  return ok;
}

bool loadOrCreateCertificate(const std::string &directory,
                             const std::vector<std::string> &addresses, Certificate &out,
                             std::string &error) {
  using nlohmann::json;
  const std::string path = directory + "\\phone-certificate.json";
  std::vector<std::string> sorted = addresses;
  std::sort(sorted.begin(), sorted.end());
  const long long now = (long long) time(nullptr);

  std::string text;
  if (readFile(path, text)) {
    json saved = json::parse(text, nullptr, false);
    if (saved.is_object() && saved.value("addresses", json::array()) == json(sorted) &&
        saved.value("expires", 0LL) > now + 24 * 3600 && saved.contains("cert") &&
        saved.contains("key")) {
      out.certPem = saved["cert"].get<std::string>();
      out.keyPem = saved["key"].get<std::string>();
      return true;
    }
  }
  const int days = 365;
  if (!createCertificate(addresses, days, out, error)) return false;
  json saved = {{"addresses", sorted},
                {"expires", now + (long long) days * 24 * 3600},
                {"cert", out.certPem},
                {"key", out.keyPem}};
  writeFile(path, saved.dump());  // best effort: without it a new one is made next run
  return true;
}

// ---------------------------------------------------------------------------
// Paths, tokens, dialogs

std::string toWslPath(const std::string &windowsPath, const std::string &distro) {
  std::string out;
  size_t start = 0;
  if (windowsPath.size() >= 3 && windowsPath[1] == ':' && isalpha((unsigned char) windowsPath[0])) {
    out = "/mnt/";
    out += (char) tolower((unsigned char) windowsPath[0]);
    start = 2;
  } else {
    // A path inside the worker's own distro, as Explorer shows it.
    for (const char *host : {"\\\\wsl.localhost\\", "\\\\wsl$\\"}) {
      std::string prefix = host + distro + "\\";
      if (windowsPath.size() >= prefix.size() &&
          _strnicmp(windowsPath.c_str(), prefix.c_str(), prefix.size()) == 0) {
        start = prefix.size() - 1;  // keep the separator: it becomes the leading '/'
        break;
      }
    }
    if (start == 0) return {};
  }
  for (size_t i = start; i < windowsPath.size(); i++) {
    out += windowsPath[i] == '\\' ? '/' : windowsPath[i];
  }
  while (out.size() > 1 && out.back() == '/') out.pop_back();
  return out;
}

std::string randomToken(size_t length) {
  static const char alphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
  std::vector<unsigned char> bytes(length);
  BCryptGenRandom(nullptr, bytes.data(), (ULONG) bytes.size(), BCRYPT_USE_SYSTEM_PREFERRED_RNG);
  std::string out(length, '\0');
  for (size_t i = 0; i < length; i++) out[i] = alphabet[bytes[i] & 63];
  return out;
}

std::string appDataDir() {
  wchar_t base[MAX_PATH] = L"";
  SHGetFolderPathW(nullptr, CSIDL_APPDATA, nullptr, SHGFP_TYPE_CURRENT, base);
  std::wstring directory = std::wstring(base) + L"\\PhoneMapper";
  CreateDirectoryW(directory.c_str(), nullptr);
  return narrow(directory);
}

std::string executableDir() {
  wchar_t path[32768];
  DWORD length = GetModuleFileNameW(nullptr, path, 32768);
  std::wstring full(path, length);
  size_t slash = full.find_last_of(L"\\/");
  return narrow(slash == std::wstring::npos ? full : full.substr(0, slash));
}

static std::string fileDialog(void *owner, const wchar_t *filter, const wchar_t *extension,
                              const std::string &defaultName, bool save) {
  wchar_t path[4096] = L"";
  std::wstring initial = widen(defaultName);
  wcsncpy(path, initial.c_str(), 4095);
  OPENFILENAMEW dialog{};
  dialog.lStructSize = sizeof(dialog);
  dialog.hwndOwner = (HWND) owner;
  dialog.lpstrFilter = filter;
  dialog.lpstrFile = path;
  dialog.nMaxFile = 4096;
  dialog.lpstrDefExt = extension;
  dialog.Flags = OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST |
                 (save ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
  BOOL chosen = save ? GetSaveFileNameW(&dialog) : GetOpenFileNameW(&dialog);
  return chosen ? narrow(path) : std::string();
}

std::string saveDialog(void *owner, const wchar_t *filter, const wchar_t *extension,
                       const std::string &defaultName) {
  return fileDialog(owner, filter, extension, defaultName, true);
}

std::string openDialog(void *owner, const wchar_t *filter) {
  return fileDialog(owner, filter, nullptr, {}, false);
}

std::vector<std::string> openDialogMulti(void *owner, const wchar_t *filter) {
  // With several files chosen, Windows returns: folder \0 name \0 name \0 \0.
  std::vector<wchar_t> buffer(1 << 18, L'\0');
  OPENFILENAMEW dialog{};
  dialog.lStructSize = sizeof(dialog);
  dialog.hwndOwner = (HWND) owner;
  dialog.lpstrFilter = filter;
  dialog.lpstrFile = buffer.data();
  dialog.nMaxFile = (DWORD) buffer.size();
  dialog.Flags = OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_EXPLORER |
                 OFN_ALLOWMULTISELECT;
  std::vector<std::string> paths;
  if (!GetOpenFileNameW(&dialog)) return paths;
  std::wstring first = buffer.data();
  const wchar_t *next = buffer.data() + first.size() + 1;
  if (*next == L'\0') {
    paths.push_back(narrow(first));  // a single file: the full path on its own
    return paths;
  }
  for (; *next; next += wcslen(next) + 1) paths.push_back(narrow(first + L"\\" + next));
  return paths;
}

// ---------------------------------------------------------------------------
// Child processes

Process::~Process() { stop(); }

unsigned long __stdcall Process::readerThread(void *self) {
  auto *process = static_cast<Process *>(self);
  std::string pending;
  char buffer[4096];
  DWORD read = 0;
  while (ReadFile((HANDLE) process->readPipe_, buffer, sizeof(buffer), &read, nullptr) && read) {
    pending.append(buffer, read);
    size_t newline;
    while ((newline = pending.find('\n')) != std::string::npos) {
      std::string line = pending.substr(0, newline);
      pending.erase(0, newline + 1);
      while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
      if (!line.empty()) process->onLine_(line);
    }
  }
  if (!pending.empty()) process->onLine_(pending);
  return 0;
}

bool Process::start(const std::wstring &commandLine,
                    std::function<void(const std::string &)> onLine, std::string &error) {
  stop();
  onLine_ = std::move(onLine);
  SECURITY_ATTRIBUTES inherit = {sizeof(inherit), nullptr, TRUE};
  HANDLE readEnd = nullptr, writeEnd = nullptr;
  if (!CreatePipe(&readEnd, &writeEnd, &inherit, 0)) {
    error = "could not create a pipe";
    return false;
  }
  SetHandleInformation(readEnd, HANDLE_FLAG_INHERIT, 0);
  HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &inherit,
                           OPEN_EXISTING, 0, nullptr);

  // The job object ends the child (and anything it started) when this app exits,
  // even if it crashes.
  HANDLE job = CreateJobObjectW(nullptr, nullptr);
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
  limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
  SetInformationJobObject(job, JobObjectExtendedLimitInformation, &limits, sizeof(limits));

  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  startup.dwFlags = STARTF_USESTDHANDLES;
  startup.hStdInput = nul;
  startup.hStdOutput = writeEnd;
  startup.hStdError = writeEnd;
  PROCESS_INFORMATION info{};
  std::wstring mutableLine = commandLine;
  SetEnvironmentVariableW(L"WSL_UTF8", L"1");
  BOOL created = CreateProcessW(nullptr, mutableLine.data(), nullptr, nullptr, TRUE,
                                CREATE_NO_WINDOW | CREATE_SUSPENDED, nullptr, nullptr, &startup,
                                &info);
  CloseHandle(writeEnd);
  if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
  if (!created) {
    error = "could not start the process (error " + std::to_string(GetLastError()) + ")";
    CloseHandle(readEnd);
    CloseHandle(job);
    return false;
  }
  AssignProcessToJobObject(job, info.hProcess);
  ResumeThread(info.hThread);
  CloseHandle(info.hThread);
  process_ = info.hProcess;
  job_ = job;
  readPipe_ = readEnd;
  thread_ = CreateThread(nullptr, 0, readerThread, this, 0, nullptr);
  return true;
}

bool Process::running() {
  return process_ && WaitForSingleObject((HANDLE) process_, 0) == WAIT_TIMEOUT;
}

int Process::exitCode() {
  DWORD code = 0;
  if (process_) GetExitCodeProcess((HANDLE) process_, &code);
  return (int) code;
}

void Process::stop() {
  if (job_) {
    TerminateJobObject((HANDLE) job_, 1);
    CloseHandle((HANDLE) job_);
    job_ = nullptr;
  }
  if (thread_) {
    // The pipe closes once the child is gone, which ends the reader.
    WaitForSingleObject((HANDLE) thread_, 3000);
    CloseHandle((HANDLE) thread_);
    thread_ = nullptr;
  }
  if (readPipe_) {
    CloseHandle((HANDLE) readPipe_);
    readPipe_ = nullptr;
  }
  if (process_) {
    CloseHandle((HANDLE) process_);
    process_ = nullptr;
  }
}

void runDetached(const std::wstring &commandLine) {
  STARTUPINFOW startup{};
  startup.cb = sizeof(startup);
  PROCESS_INFORMATION info{};
  std::wstring mutableLine = commandLine;
  if (CreateProcessW(nullptr, mutableLine.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                     nullptr, nullptr, &startup, &info)) {
    WaitForSingleObject(info.hProcess, 8000);
    CloseHandle(info.hThread);
    CloseHandle(info.hProcess);
  }
}

}  // namespace platform

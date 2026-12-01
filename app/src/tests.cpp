// Unit tests for the parts of the app that need no window: build.cmd test

#include "common.h"

#include <wincrypt.h>

#include <cmath>
#include <cstring>
#include <iostream>

#include "net.h"
#include "platform.h"
#include "scan.h"
#include "viewer.h"

static int g_failures = 0, g_checks = 0;

#define CHECK(condition)                                                      \
  do {                                                                        \
    g_checks++;                                                               \
    if (!(condition)) {                                                       \
      g_failures++;                                                           \
      std::cout << "  FAILED " << __FILE__ << ":" << __LINE__ << "  " #condition "\n"; \
    }                                                                         \
  } while (0)

template <typename F>
static bool throwsError(F &&function, const char *containing = nullptr) {
  try {
    function();
  } catch (const scan::Error &error) {
    return !containing || std::strstr(error.what(), containing);
  } catch (const std::exception &) {
    return containing == nullptr;
  }
  return false;
}

static std::string pointsMessage(int index, const std::vector<std::array<float, 3>> &xyz,
                                 const std::vector<std::array<uint8_t, 3>> &rgb,
                                 const std::vector<uint8_t> &conf) {
  std::string payload;
  for (auto &p : xyz) payload.append((const char *) p.data(), 12);
  for (auto &c : rgb) payload.append((const char *) c.data(), 3);
  payload.append((const char *) conf.data(), conf.size());
  scan::json header = {{"type", "points"}, {"keyframe", index}, {"frame_id", index * 3},
                       {"count", conf.size()},
                       {"pose", {1, 0, 0, 5, 0, 1, 0, 6, 0, 0, 1, 7, 0, 0, 0, 1}}};
  return scan::pack(header, payload);
}

static std::string sampleMessage(int index) {
  return pointsMessage(index, {{1, 2, 3}, {-4, 5.5f, 6}, {7, 8, 9}},
                       {{10, 20, 30}, {40, 50, 60}, {70, 80, 90}}, {5, 200, 100});
}

static void testFraming() {
  std::cout << "framing\n";
  std::string packed = scan::pack({{"type", "frame"}, {"id", 7}}, std::string("\x01\x02\x03", 3));
  scan::json header;
  std::string_view payload;
  scan::unpack(packed, header, payload);
  CHECK(header["type"] == "frame" && header["id"] == 7);
  CHECK(payload == std::string_view("\x01\x02\x03", 3));
  CHECK(throwsError([] { scan::json h; std::string_view p; scan::unpack("\x01", h, p); }));
  CHECK(throwsError([] {
    scan::json h; std::string_view p;
    scan::unpack(std::string("\xff\xff\xff\x7f{}", 6), h, p);
  }));
  CHECK(throwsError([] {
    scan::json h; std::string_view p;
    scan::unpack(scan::pack(scan::json::array({1, 2})), h, p);
  }));
}

static void testPoints() {
  std::cout << "points messages\n";
  scan::Keyframe keyframe = scan::decodePoints(sampleMessage(4));
  CHECK(keyframe.index == 4 && keyframe.frameId == 12 && keyframe.count() == 3);
  CHECK(keyframe.xyz[3] == -4 && keyframe.xyz[4] == 5.5f && keyframe.xyz[8] == 9);
  CHECK(keyframe.rgb[3] == 40 && keyframe.rgb[5] == 60);
  CHECK(keyframe.conf[1] == 200);
  CHECK(keyframe.pose[3] == 5 && keyframe.pose[7] == 6 && keyframe.pose[11] == 7);
  std::string truncated = sampleMessage(0);
  truncated.pop_back();
  CHECK(throwsError([&] { scan::decodePoints(truncated); }, "wrong size"));
  CHECK(throwsError([] { scan::decodePoints(scan::pack({{"type", "frame"}})); }, "not a points"));
}

static void testPly() {
  std::cout << "PLY export\n";
  scan::Keyframe keyframe = scan::decodePoints(sampleMessage(0));
  std::array<float, 9> flip{1, 0, 0, 0, -1, 0, 0, 0, -1};  // half turn about x
  std::string ply = scan::buildPly({&keyframe}, 100, flip);
  size_t body = ply.find("end_header\n") + 11;
  CHECK(ply.find("element vertex 2\n") != std::string::npos);
  CHECK(ply.size() - body == 2 * 15);
  float first[3];
  std::memcpy(first, ply.data() + body, 12);
  CHECK(first[0] == -4 && first[1] == -5.5f && first[2] == -6);
  CHECK((uint8_t) ply[body + 12] == 40 && (uint8_t) ply[body + 14] == 60);
}

static void testScanFile() {
  std::cout << "scan files\n";
  scan::Keyframe a = scan::decodePoints(sampleMessage(0));
  scan::Keyframe b = scan::decodePoints(sampleMessage(1));
  b.xyz.resize(6);
  b.rgb.resize(6);
  b.conf.resize(2);
  scan::ScanMeta meta;
  meta.up = {0.1f, -0.9f, 0.2f};
  meta.intrinsics = {400, 410, 250, 140};
  meta.width = 640;
  meta.height = 360;
  std::string bytes = scan::buildScan(meta, {&a, &b});

  scan::ScanMeta parsedMeta;
  std::vector<scan::Keyframe> parsed;
  scan::parseScan(bytes, parsedMeta, parsed);
  CHECK(parsed.size() == 2);
  CHECK(parsedMeta.up == meta.up && parsedMeta.intrinsics == meta.intrinsics);
  CHECK(parsedMeta.width == 640 && parsedMeta.height == 360);
  CHECK(parsed[0].xyz == a.xyz && parsed[0].rgb == a.rgb && parsed[0].conf == a.conf);
  CHECK(parsed[1].count() == 2 && parsed[1].index == 1 && parsed[1].pose == b.pose);

  CHECK(throwsError([&] { scan::parseScan("not a scan file at all", parsedMeta, parsed); },
                    "not a Phone Mapper scan"));
  CHECK(throwsError([&] {
    scan::parseScan(std::string_view(bytes).substr(0, bytes.size() - 5), parsedMeta, parsed);
  }, "truncated"));
}

static void testResultParsing() {
  std::cout << "worker results\n";
  scan::json message = {{"type", "result"}, {"id", 9}, {"state", "tracking"}, {"keyframe", true},
                        {"keyframes", 12}, {"pending", 0}, {"ms", 431.5},
                        {"pose", {1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3, 0, 0, 0, 1}},
                        {"intrinsics", {460, 461, 256, 144}}, {"up", {0, -1, 0}}};
  net::Result result = net::parseResult(message);
  CHECK(result.id == 9 && result.state == "tracking" && result.keyframe && result.keyframes == 12);
  CHECK(result.hasPose && result.pose[7] == 2 && result.hasIntrinsics && result.intrinsics[1] == 461);
  CHECK(result.hasUp && result.up[1] == -1 && result.ms == 431.5);
  // Malformed fields are ignored rather than trusted.
  net::Result partial = net::parseResult({{"state", "initialising"}, {"pose", {1, 2, 3}},
                                          {"id", "seven"}, {"up", "down"}});
  CHECK(partial.state == "initialising" && !partial.hasPose && !partial.hasUp && partial.id == 0);
}

static void testAddresses() {
  std::cout << "address ranking and paths\n";
  std::vector<platform::Adapter> adapters = {
      {"vEthernet (WSL)", "172.18.80.1"}, {"Ethernet 2", "192.168.56.1"},
      {"WiFi", "192.168.1.20"},          {"Ethernet", "169.254.3.4"},
      {"Mobile", "100.70.1.2"}};
  auto ranked = platform::rankAddresses(adapters, "192.168.1.20");
  CHECK(ranked.size() == 4 && ranked[0] == "192.168.1.20" && ranked[1] == "192.168.56.1");
  CHECK(ranked[2] == "100.70.1.2" && ranked[3] == "172.18.80.1");
  CHECK(platform::rankAddresses(adapters, "")[0] == "192.168.56.1");

  CHECK(platform::toWslPath("C:\\Users\\me\\My App") == "/mnt/c/Users/me/My App");
  CHECK(platform::toWslPath("J:\\software engineering\\x\\") == "/mnt/j/software engineering/x");
  CHECK(platform::toWslPath("\\\\server\\share").empty());
  // Files inside the worker's own distro map to plain Linux paths; other distros do not.
  CHECK(platform::toWslPath("\\\\wsl.localhost\\Ubuntu-24.04\\home\\mapper\\a b.mp4") ==
        "/home/mapper/a b.mp4");
  CHECK(platform::toWslPath("\\\\wsl$\\ubuntu-24.04\\tmp\\x") == "/tmp/x");
  CHECK(platform::toWslPath("\\\\wsl.localhost\\Debian\\home\\x").empty());

  std::string token = platform::randomToken(16);
  CHECK(token.size() == 16 && token != platform::randomToken(16));
  CHECK(token.find_first_not_of(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_") == std::string::npos);
}

static std::vector<unsigned char> fromPem(const std::string &pem) {
  DWORD size = 0;
  CryptStringToBinaryA(pem.c_str(), 0, CRYPT_STRING_BASE64HEADER, nullptr, &size, nullptr, nullptr);
  std::vector<unsigned char> der(size);
  CryptStringToBinaryA(pem.c_str(), 0, CRYPT_STRING_BASE64HEADER, der.data(), &size, nullptr, nullptr);
  der.resize(size);
  return der;
}

static void testCertificate() {
  std::cout << "certificate\n";
  platform::Certificate certificate;
  std::string error;
  bool created = platform::createCertificate({"192.168.1.20", "10.0.0.7"}, 365, certificate, error);
  CHECK(created);
  if (!created) {
    std::cout << "  " << error << "\n";
    return;
  }
  CHECK(certificate.certPem.find("-----BEGIN CERTIFICATE-----") == 0);
  CHECK(certificate.keyPem.find("-----BEGIN EC PRIVATE KEY-----") == 0);

  std::vector<unsigned char> key = fromPem(certificate.keyPem);
  // SEC1 ECPrivateKey for P-256: fixed 121 bytes, key at offset 7 (where Mongoose reads it).
  CHECK(key.size() == 121 && key[0] == 0x30 && key[5] == 0x04 && key[6] == 0x20);

  std::vector<unsigned char> der = fromPem(certificate.certPem);
  PCCERT_CONTEXT context =
      CertCreateCertificateContext(X509_ASN_ENCODING, der.data(), (DWORD) der.size());
  CHECK(context != nullptr);
  if (!context) return;
  // The certificate's public key must be the one in the private key file.
  const CRYPT_BIT_BLOB &publicKey = context->pCertInfo->SubjectPublicKeyInfo.PublicKey;
  CHECK(publicKey.cbData == 65 && std::memcmp(publicKey.pbData, key.data() + 56, 65) == 0);
  CHECK(std::string(context->pCertInfo->SignatureAlgorithm.pszObjId) == szOID_ECDSA_SHA256);

  PCERT_EXTENSION extension = CertFindExtension(szOID_SUBJECT_ALT_NAME2,
                                                context->pCertInfo->cExtension,
                                                context->pCertInfo->rgExtension);
  CHECK(extension != nullptr);
  int addresses = 0, names = 0;
  if (extension) {
    CERT_ALT_NAME_INFO *info = nullptr;
    DWORD size = 0;
    if (CryptDecodeObjectEx(X509_ASN_ENCODING, X509_ALTERNATE_NAME, extension->Value.pbData,
                            extension->Value.cbData, CRYPT_DECODE_ALLOC_FLAG, nullptr, &info, &size)) {
      for (DWORD i = 0; i < info->cAltEntry; i++) {
        const CERT_ALT_NAME_ENTRY &entry = info->rgAltEntry[i];
        if (entry.dwAltNameChoice == CERT_ALT_NAME_IP_ADDRESS && entry.IPAddress.cbData == 4) {
          const BYTE *ip = entry.IPAddress.pbData;
          addresses += (ip[0] == 192 && ip[1] == 168 && ip[2] == 1 && ip[3] == 20) ||
                       (ip[0] == 10 && ip[1] == 0 && ip[2] == 0 && ip[3] == 7);
        } else if (entry.dwAltNameChoice == CERT_ALT_NAME_DNS_NAME) {
          names += std::wstring(entry.pwszDNSName) == L"localhost";
        }
      }
      LocalFree(info);
    }
  }
  CHECK(addresses == 2 && names == 1);
  // Valid now, and for roughly a year.
  CHECK(CertVerifyTimeValidity(nullptr, context->pCertInfo) == 0);
  CertFreeCertificateContext(context);

  // Saved certificates are reused until the PC's addresses change.
  wchar_t temp[MAX_PATH];
  GetTempPathW(MAX_PATH, temp);
  std::string directory = narrow(temp) + "phone-mapper-test-" + platform::randomToken(8);
  CreateDirectoryW(widen(directory).c_str(), nullptr);
  platform::Certificate first, second, third;
  CHECK(platform::loadOrCreateCertificate(directory, {"192.168.1.20"}, first, error));
  CHECK(platform::loadOrCreateCertificate(directory, {"192.168.1.20"}, second, error));
  CHECK(platform::loadOrCreateCertificate(directory, {"192.168.1.99"}, third, error));
  CHECK(first.certPem == second.certPem && first.certPem != third.certPem);
  DeleteFileW(widen(directory + "\\phone-certificate.json").c_str());
  RemoveDirectoryW(widen(directory).c_str());
}

static bool closeTo(Vec3 a, Vec3 b) { return (a - b).length() < 1e-5f; }

static void testRotation() {
  std::cout << "up-direction rotation\n";
  // Default: model y-down becomes viewer y-up by a half turn about x.
  auto flip = rotationBetween({0, -1, 0}, {0, 1, 0});
  CHECK(closeTo(rotate(flip, {0, -1, 0}), {0, 1, 0}));
  CHECK(closeTo(rotate(flip, {1, 0, 0}), {1, 0, 0}));
  CHECK(closeTo(rotate(flip, {0, 0, 1}), {0, 0, -1}));
  // A tilted phone: the measured up still lands on +Y and lengths are preserved.
  Vec3 up = Vec3{0.2f, -0.9f, 0.3f}.normalized();
  auto tilted = rotationBetween(up, {0, 1, 0});
  CHECK(closeTo(rotate(tilted, up), {0, 1, 0}));
  Vec3 a = rotate(tilted, {1, 0, 0}), b = rotate(tilted, {0, 0, 1});
  CHECK(std::fabs(a.length() - 1) < 1e-5f && std::fabs(a.dot(b)) < 1e-5f);
  CHECK(closeTo(a.cross(rotate(tilted, {0, 1, 0})), b));  // still right-handed
  auto same = rotationBetween({0, 1, 0}, {0, 1, 0});
  CHECK(closeTo(rotate(same, {1, 2, 3}), {1, 2, 3}));
}

int main() {
  testFraming();
  testPoints();
  testPly();
  testScanFile();
  testResultParsing();
  testAddresses();
  testCertificate();
  testRotation();
  std::cout << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
  return g_failures ? 1 : 0;
}

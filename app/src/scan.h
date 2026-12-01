// Map data and its wire/file formats. No windowing or networking in here, so
// everything is covered by tests.cpp.
//
// Binary messages shared with the worker (see worker/protocol.py):
//   uint32 little-endian header length | header JSON (UTF-8) | payload
#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "json.hpp"

namespace scan {

using json = nlohmann::json;

/** One keyframe's points, in the model's coordinates (x right, y down, z forward). */
struct Keyframe {
  int index = 0;
  int frameId = 0;
  std::array<float, 16> pose{};      // camera-to-world, row-major
  float footprint = 0;               // point spacing per unit of distance from the camera
  std::vector<float> xyz;            // count * 3
  std::vector<uint8_t> rgb;          // count * 3
  std::vector<uint8_t> conf;         // count, model confidence mapped to 0-255
  size_t count() const { return conf.size(); }
};

struct ScanMeta {
  std::array<float, 3> up{0, -1, 0};            // "up" in model coordinates
  std::array<float, 4> intrinsics{460, 460, 256, 144};  // fx, fy, cx, cy
  int width = 512, height = 288;
};

struct Error : std::runtime_error {
  using std::runtime_error::runtime_error;
};

std::string pack(const json &header, std::string_view payload = {});
/** Split a framed message; `payload` views into `message`. Throws scan::Error. */
void unpack(std::string_view message, json &header, std::string_view &payload);

/** Decode a worker `points` message: xyz f32 LE | rgb u8 | conf u8. Throws scan::Error. */
Keyframe decodePoints(std::string_view message);

/**
 * Binary little-endian PLY of every point with confidence >= minConf.
 * `rotation` (row-major 3x3) is applied so the file is upright.
 */
std::string buildPly(const std::vector<const Keyframe *> &keyframes, int minConf,
                     const std::array<float, 9> &rotation);

/**
 * Whole-scan file:
 *   "PMSCAN1\n" | uint32 meta length | meta JSON |
 *   per keyframe: uint32 header length | header JSON | xyz | rgb | conf
 */
std::string buildScan(const ScanMeta &meta, const std::vector<const Keyframe *> &keyframes);
void parseScan(std::string_view bytes, ScanMeta &meta, std::vector<Keyframe> &keyframes);

}  // namespace scan

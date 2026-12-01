#include "scan.h"

#include <cstring>

namespace scan {

namespace {

const std::string_view kMagic = "PMSCAN1\n";

uint32_t readU32(std::string_view bytes, size_t offset) {
  uint32_t value;
  std::memcpy(&value, bytes.data() + offset, 4);  // x86-64 is little-endian
  return value;
}

void appendU32(std::string &out, uint32_t value) {
  out.append(reinterpret_cast<const char *>(&value), 4);
}

json parseJson(std::string_view text, const char *what) {
  json value = json::parse(text.begin(), text.end(), nullptr, false);
  if (value.is_discarded() || !value.is_object()) throw Error(what);
  return value;
}

/** Fill a keyframe's arrays from `count * 16` payload bytes. */
void readArrays(std::string_view payload, size_t count, Keyframe &keyframe) {
  keyframe.xyz.resize(count * 3);
  keyframe.rgb.resize(count * 3);
  keyframe.conf.resize(count);
  std::memcpy(keyframe.xyz.data(), payload.data(), count * 12);
  std::memcpy(keyframe.rgb.data(), payload.data() + count * 12, count * 3);
  std::memcpy(keyframe.conf.data(), payload.data() + count * 15, count);
}

void readHeader(const json &header, Keyframe &keyframe, size_t &count) {
  if (!header.contains("count") || !header["count"].is_number_unsigned()) {
    throw Error("keyframe header has no valid point count");
  }
  count = header["count"].get<size_t>();
  keyframe.index = header.value("keyframe", 0);
  keyframe.frameId = header.value("frame_id", 0);
  keyframe.footprint = header.value("footprint", 0.0f);
  keyframe.pose = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  if (header.contains("pose") && header["pose"].is_array() && header["pose"].size() == 16) {
    for (size_t i = 0; i < 16; i++) keyframe.pose[i] = header["pose"][i].get<float>();
  }
}

}  // namespace

std::string pack(const json &header, std::string_view payload) {
  std::string encoded = header.dump();
  std::string out;
  out.reserve(4 + encoded.size() + payload.size());
  appendU32(out, (uint32_t) encoded.size());
  out += encoded;
  out.append(payload.data(), payload.size());
  return out;
}

void unpack(std::string_view message, json &header, std::string_view &payload) {
  if (message.size() < 4) throw Error("binary message too short");
  size_t length = readU32(message, 0);
  if (length > message.size() - 4) throw Error("header overruns the message");
  header = parseJson(message.substr(4, length), "message header is not a JSON object");
  payload = message.substr(4 + length);
}

Keyframe decodePoints(std::string_view message) {
  json header;
  std::string_view payload;
  unpack(message, header, payload);
  if (header.value("type", "") != "points") throw Error("not a points message");
  Keyframe keyframe;
  size_t count;
  readHeader(header, keyframe, count);
  if (payload.size() != count * 16) throw Error("points payload has the wrong size");
  readArrays(payload, count, keyframe);
  return keyframe;
}

std::string buildPly(const std::vector<const Keyframe *> &keyframes, int minConf,
                     const std::array<float, 9> &m) {
  size_t total = 0;
  for (const Keyframe *keyframe : keyframes) {
    for (uint8_t c : keyframe->conf) total += c >= minConf;
  }
  std::string out =
      "ply\nformat binary_little_endian 1.0\n"
      "comment Phone Mapper scan; arbitrary scale\n"
      "element vertex " + std::to_string(total) + "\n"
      "property float x\nproperty float y\nproperty float z\n"
      "property uchar red\nproperty uchar green\nproperty uchar blue\n"
      "end_header\n";
  size_t offset = out.size();
  out.resize(offset + total * 15);
  char *cursor = out.data() + offset;
  for (const Keyframe *keyframe : keyframes) {
    for (size_t i = 0; i < keyframe->count(); i++) {
      if (keyframe->conf[i] < minConf) continue;
      const float *p = &keyframe->xyz[i * 3];
      float rotated[3] = {
          m[0] * p[0] + m[1] * p[1] + m[2] * p[2],
          m[3] * p[0] + m[4] * p[1] + m[5] * p[2],
          m[6] * p[0] + m[7] * p[1] + m[8] * p[2],
      };
      std::memcpy(cursor, rotated, 12);
      std::memcpy(cursor + 12, &keyframe->rgb[i * 3], 3);
      cursor += 15;
    }
  }
  return out;
}

std::string buildScan(const ScanMeta &meta, const std::vector<const Keyframe *> &keyframes) {
  json metaJson = {
      {"version", 1},
      {"up", meta.up},
      {"intrinsics", meta.intrinsics},
      {"imageSize", {meta.width, meta.height}},
      {"keyframes", keyframes.size()},
  };
  std::string out(kMagic);
  std::string encoded = metaJson.dump();
  appendU32(out, (uint32_t) encoded.size());
  out += encoded;
  for (const Keyframe *keyframe : keyframes) {
    json header = {
        {"keyframe", keyframe->index},
        {"frame_id", keyframe->frameId},
        {"count", keyframe->count()},
        {"pose", keyframe->pose},
        {"footprint", keyframe->footprint},
    };
    encoded = header.dump();
    appendU32(out, (uint32_t) encoded.size());
    out += encoded;
    size_t count = keyframe->count();
    out.append(reinterpret_cast<const char *>(keyframe->xyz.data()), count * 12);
    out.append(reinterpret_cast<const char *>(keyframe->rgb.data()), count * 3);
    out.append(reinterpret_cast<const char *>(keyframe->conf.data()), count);
  }
  return out;
}

void parseScan(std::string_view bytes, ScanMeta &meta, std::vector<Keyframe> &keyframes) {
  if (bytes.substr(0, kMagic.size()) != kMagic) {
    throw Error("This is not a Phone Mapper scan file.");
  }
  size_t offset = kMagic.size();
  auto take = [&](size_t length) {
    if (length > bytes.size() - offset) throw Error("The scan file is truncated.");
    std::string_view chunk = bytes.substr(offset, length);
    offset += length;
    return chunk;
  };
  auto takeLength = [&]() -> size_t {
    if (bytes.size() - offset < 4) throw Error("The scan file is truncated.");
    uint32_t length = readU32(bytes, offset);
    offset += 4;
    return length;
  };

  json metaJson = parseJson(take(takeLength()), "The scan file is corrupt.");
  meta = ScanMeta{};
  if (metaJson.contains("up") && metaJson["up"].is_array() && metaJson["up"].size() == 3) {
    for (size_t i = 0; i < 3; i++) meta.up[i] = metaJson["up"][i].get<float>();
  }
  if (metaJson.contains("intrinsics") && metaJson["intrinsics"].is_array() &&
      metaJson["intrinsics"].size() == 4) {
    for (size_t i = 0; i < 4; i++) meta.intrinsics[i] = metaJson["intrinsics"][i].get<float>();
  }
  if (metaJson.contains("imageSize") && metaJson["imageSize"].is_array() &&
      metaJson["imageSize"].size() == 2) {
    meta.width = metaJson["imageSize"][0].get<int>();
    meta.height = metaJson["imageSize"][1].get<int>();
  }

  keyframes.clear();
  while (offset < bytes.size()) {
    json header = parseJson(take(takeLength()), "The scan file is corrupt.");
    Keyframe keyframe;
    size_t count;
    try {
      readHeader(header, keyframe, count);
    } catch (const json::exception &) {
      throw Error("The scan file is corrupt.");
    }
    if (count > (bytes.size() - offset) / 16) throw Error("The scan file is truncated.");
    readArrays(take(count * 16), count, keyframe);
    keyframes.push_back(std::move(keyframe));
  }
}

}  // namespace scan

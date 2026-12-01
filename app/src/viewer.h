// OpenGL point-cloud viewer for a growing map.
//
// The model's world uses OpenCV axes (x right, y down, z forward, as seen by the
// first camera) at an arbitrary scale. Everything from the model is drawn through
// a rotation that turns the measured "up" direction into +Y.
#pragma once

#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "scan.h"

struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3 operator+(const Vec3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
  float dot(const Vec3 &o) const { return x * o.x + y * o.y + z * o.z; }
  Vec3 cross(const Vec3 &o) const {
    return {y * o.z - z * o.y, z * o.x - x * o.z, x * o.y - y * o.x};
  }
  float length() const { return std::sqrt(dot(*this)); }
  Vec3 normalized() const {
    float l = length();
    return l > 1e-12f ? *this * (1.0f / l) : Vec3{0, 0, 0};
  }
};

/** Row-major 3x3 rotation taking unit vector `from` onto unit vector `to`. */
std::array<float, 9> rotationBetween(Vec3 from, Vec3 to);

inline Vec3 rotate(const std::array<float, 9> &m, const Vec3 &v) {
  return {m[0] * v.x + m[1] * v.y + m[2] * v.z, m[3] * v.x + m[4] * v.y + m[5] * v.z,
          m[6] * v.x + m[7] * v.y + m[8] * v.z};
}

class Viewer {
 public:
  // Display settings, edited directly by the UI.
  float pointSize = 1.0f;     // multiplier on the automatic size
  int minConfidence = 13;     // 0-255; points below are hidden
  bool showCameras = true;    // keyframe cameras, the path and the live camera
  bool follow = false;
  float cutHeight = 1.0f;     // 0-1 of the scene height; points above are hidden
  float cutFloor = 0.0f;      // 0-1 of the scene height; points below are hidden
  static constexpr float kRangeOff = 5.0f;
  float maxRange = kRangeOff; // hide points further than this (x scene size) from their camera
  int colorMode = 0;          // 0 photo, 1 height, 2 confidence
  float brightness = 1.0f;
  float saturation = 1.0f;
  float fovDegrees = 60.0f;   // vertical field of view
  float cameraSize = 1.0f;    // multiplier on the camera markers
  float flySpeed = 1.0f;      // multiplier on W A S D movement

  bool init(std::string &error);
  void clear();

  /** Measured up direction in model coordinates; null restores the default. */
  void setUp(const std::array<float, 3> *up);
  void setIntrinsics(const std::array<float, 4> &intrinsics, int width, int height);
  void addKeyframe(scan::Keyframe keyframe);
  void setLivePose(const std::array<float, 16> &pose);

  void fitView();
  void topView();
  /** Draw into the given framebuffer rectangle (origin bottom-left, pixels). */
  void render(int x, int y, int width, int height, float dt);

  // Navigation. Pixel arguments are relative to the viewport's top-left corner.
  void orbit(float dx, float dy);
  void pan(float dx, float dy);
  void zoom(float steps);
  /** Move along camera axes: `right`, `up`, `forward` in -1..1. Ends follow mode. */
  void fly(float right, float up, float forward, float dt, bool boost);
  /** Orbit around the nearest visible point under the cursor. Returns false if none. */
  bool focusAt(float px, float py);

  size_t keyframeCount() const { return keyframes_.size(); }
  size_t pointCount() const { return pointCount_; }
  size_t trailLength() const { return trail_.size() / 3; }
  float scale() const { return scale_; }
  /** Row-major rotation from model coordinates to the viewer's Y-up frame. */
  const std::array<float, 9> &rotation() const { return rotation_; }
  scan::ScanMeta meta() const { return meta_; }
  std::vector<const scan::Keyframe *> keyframes() const;

 private:
  struct Chunk {
    scan::Keyframe data;
    unsigned vao = 0, buffers[3] = {0, 0, 0};
  };

  void updateBounds();
  float maxHeight() const;
  float minHeight() const;
  float fovRadians() const { return fovDegrees * 3.14159265f / 180.0f; }
  void rebuildMarkers();
  void appendFrustum(std::vector<float> &out, const std::array<float, 16> &pose, float depth) const;
  void applyFollow(float dt);
  void viewProjection(float view[16], float projection[16]) const;

  std::vector<Chunk> keyframes_;
  size_t pointCount_ = 0;
  scan::ScanMeta meta_;
  std::array<float, 9> rotation_{1, 0, 0, 0, -1, 0, 0, 0, -1};
  std::vector<float> trail_;
  bool hasLive_ = false;
  std::array<float, 16> livePose_{};

  Vec3 center_{0, 0, 0};
  float scale_ = 1.0f;
  float heightLow_ = -1.0f, heightHigh_ = 1.0f;
  bool fitted_ = false;

  Vec3 eye_{1.5f, 1.2f, 2.5f};
  Vec3 target_{0, 0, 0};
  int viewportWidth_ = 1, viewportHeight_ = 1;

  unsigned pointProgram_ = 0, lineProgram_ = 0;
  int uPointMv_ = -1, uPointProj_ = -1, uPointSize_ = -1, uPointMinConf_ = -1, uPointViewport_ = -1;
  int uPointUp_ = -1, uPointMaxHeight_ = -1;
  int uPointOrigin_ = -1, uPointFootprint_ = -1, uPointSizeFactor_ = -1;
  int uPointMinHeight_ = -1, uPointMaxRange_ = -1, uPointColorMode_ = -1;
  int uPointHeightLow_ = -1, uPointHeightSpan_ = -1, uPointBrightness_ = -1, uPointSaturation_ = -1;
  float builtCameraSize_ = 1.0f;
  int uLineMvp_ = -1, uLineColor_ = -1;
  unsigned lineVao_ = 0, lineVbo_ = 0;
  bool markersDirty_ = true;
  int cameraVertices_ = 0, liveVertices_ = 0, trailVertices_ = 0;
};

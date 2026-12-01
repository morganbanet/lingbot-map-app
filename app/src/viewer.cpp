#include "viewer.h"

#include <algorithm>

#include "gl.h"

namespace {

const size_t kMaxTrail = 20000;

const char *kPointVertex = R"(#version 330
in vec3 position;
in vec3 color;
in float conf;
uniform mat4 uMv;
uniform mat4 uProj;
uniform float uSize;       // fallback point diameter in world units
uniform vec3 uOrigin;      // this keyframe's camera position
uniform float uFootprint;  // pixel spacing per unit distance from that camera
uniform float uSizeFactor; // user multiplier
uniform float uMinConf;
uniform float uViewport;
uniform vec3 uUp;         // model-space direction of "up"
uniform float uMaxHeight; // points higher than this are hidden (ceiling cut)
uniform float uMinHeight; // points lower than this are hidden (floor cut)
uniform float uMaxRange;  // points further than this from their camera are hidden
uniform float uColorMode; // 0 photo, 1 height, 2 confidence
uniform float uHeightLow; // height range of the scene, for colouring by height
uniform float uHeightSpan;
uniform float uBrightness;
uniform float uSaturation;
out vec3 vColor;

// Blue - cyan - green - yellow - red.
vec3 ramp(float t) {
  t = clamp(t, 0.0, 1.0) * 4.0;
  if (t < 1.0) return mix(vec3(0.13, 0.25, 0.85), vec3(0.10, 0.75, 0.90), t);
  if (t < 2.0) return mix(vec3(0.10, 0.75, 0.90), vec3(0.20, 0.80, 0.30), t - 1.0);
  if (t < 3.0) return mix(vec3(0.20, 0.80, 0.30), vec3(0.95, 0.85, 0.20), t - 2.0);
  return mix(vec3(0.95, 0.85, 0.20), vec3(0.90, 0.20, 0.15), t - 3.0);
}

void main() {
  vec4 mv = uMv * vec4(position, 1.0);
  gl_Position = uProj * mv;
  // Each point stands for one pixel of its keyframe, and a pixel covers more
  // surface the further it was from that camera. Drawing the point at that
  // size (plus a little overlap) makes neighbours just touch: surfaces look
  // solid up close without turning into blobs far away.
  float range = distance(position, uOrigin);
  float world = uFootprint > 0.0 ? range * uFootprint * 1.45 * uSizeFactor : uSize;
  float pixels = world * uViewport * uProj[1][1] / max(-mv.z, 1e-6);
  gl_PointSize = clamp(pixels, 1.0, 64.0);
  float height = dot(uUp, position);
  bool hidden = conf < uMinConf || height > uMaxHeight || height < uMinHeight ||
                (uFootprint > 0.0 && range > uMaxRange);
  if (hidden) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);

  vec3 shade = color;
  if (uColorMode > 1.5) shade = ramp(conf * 255.0 / 110.0);  // byte 110 is confidence 5.3
  else if (uColorMode > 0.5) shade = ramp((height - uHeightLow) / max(uHeightSpan, 1e-6));
  float grey = dot(shade, vec3(0.299, 0.587, 0.114));
  vColor = clamp(mix(vec3(grey), shade, uSaturation) * uBrightness, 0.0, 1.0);
}
)";

const char *kPointFragment = R"(#version 330
in vec3 vColor;
out vec4 fragColor;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  if (dot(d, d) > 0.25) discard;
  fragColor = vec4(vColor, 1.0);
}
)";

const char *kLineVertex = R"(#version 330
in vec3 position;
uniform mat4 uMvp;
void main() { gl_Position = uMvp * vec4(position, 1.0); }
)";

const char *kLineFragment = R"(#version 330
uniform vec4 uColor;
out vec4 fragColor;
void main() { fragColor = uColor; }
)";

// Column-major 4x4 helpers (OpenGL convention).
void multiply(const float a[16], const float b[16], float out[16]) {
  float r[16];
  for (int c = 0; c < 4; c++) {
    for (int row = 0; row < 4; row++) {
      r[c * 4 + row] = a[0 * 4 + row] * b[c * 4 + 0] + a[1 * 4 + row] * b[c * 4 + 1] +
                       a[2 * 4 + row] * b[c * 4 + 2] + a[3 * 4 + row] * b[c * 4 + 3];
    }
  }
  std::copy(r, r + 16, out);
}

void perspective(float fovY, float aspect, float zNear, float zFar, float out[16]) {
  float f = 1.0f / std::tan(fovY / 2);
  std::fill(out, out + 16, 0.0f);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (zFar + zNear) / (zNear - zFar);
  out[11] = -1;
  out[14] = 2 * zFar * zNear / (zNear - zFar);
}

void lookAt(Vec3 eye, Vec3 target, float out[16]) {
  Vec3 f = (target - eye).normalized();
  Vec3 up{0, 1, 0};
  if (std::fabs(f.y) > 0.999f) up = {0, 0, -1};  // looking straight down or up
  Vec3 s = f.cross(up).normalized();
  Vec3 u = s.cross(f);
  float m[16] = {s.x, u.x, -f.x, 0, s.y, u.y, -f.y, 0, s.z, u.z, -f.z, 0,
                 -s.dot(eye), -u.dot(eye), f.dot(eye), 1};
  std::copy(m, m + 16, out);
}

void fromRotation(const std::array<float, 9> &r, float out[16]) {
  float m[16] = {r[0], r[3], r[6], 0, r[1], r[4], r[7], 0, r[2], r[5], r[8], 0, 0, 0, 0, 1};
  std::copy(m, m + 16, out);
}

float median(std::vector<float> &values) {
  size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  return values[middle];
}

}  // namespace

std::array<float, 9> rotationBetween(Vec3 from, Vec3 to) {
  from = from.normalized();
  to = to.normalized();
  float cosine = from.dot(to);
  Vec3 axis = from.cross(to);
  if (cosine < -0.99999f) {
    // Opposite vectors: half a turn about an axis perpendicular to `from`. Prefer
    // the x axis, so the default (model y-down to viewer y-up) keeps left and right.
    Vec3 other = std::fabs(from.x) < 0.9f ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    Vec3 a = (other - from * from.dot(other)).normalized();
    return {2 * a.x * a.x - 1, 2 * a.x * a.y,     2 * a.x * a.z,
            2 * a.x * a.y,     2 * a.y * a.y - 1, 2 * a.y * a.z,
            2 * a.x * a.z,     2 * a.y * a.z,     2 * a.z * a.z - 1};
  }
  // Rodrigues' formula written for the unnormalised axis.
  float k = 1.0f / (1.0f + cosine);
  return {cosine + k * axis.x * axis.x, k * axis.x * axis.y - axis.z, k * axis.x * axis.z + axis.y,
          k * axis.x * axis.y + axis.z, cosine + k * axis.y * axis.y, k * axis.y * axis.z - axis.x,
          k * axis.x * axis.z - axis.y, k * axis.y * axis.z + axis.x, cosine + k * axis.z * axis.z};
}

bool Viewer::init(std::string &error) {
  const char *pointAttributes[] = {"position", "color", "conf", nullptr};
  pointProgram_ = gl::buildProgram(kPointVertex, kPointFragment, pointAttributes, error);
  const char *lineAttributes[] = {"position", nullptr};
  lineProgram_ = gl::buildProgram(kLineVertex, kLineFragment, lineAttributes, error);
  if (!pointProgram_ || !lineProgram_) return false;
  uPointMv_ = gl::GetUniformLocation(pointProgram_, "uMv");
  uPointProj_ = gl::GetUniformLocation(pointProgram_, "uProj");
  uPointSize_ = gl::GetUniformLocation(pointProgram_, "uSize");
  uPointMinConf_ = gl::GetUniformLocation(pointProgram_, "uMinConf");
  uPointViewport_ = gl::GetUniformLocation(pointProgram_, "uViewport");
  uPointUp_ = gl::GetUniformLocation(pointProgram_, "uUp");
  uPointOrigin_ = gl::GetUniformLocation(pointProgram_, "uOrigin");
  uPointMinHeight_ = gl::GetUniformLocation(pointProgram_, "uMinHeight");
  uPointMaxRange_ = gl::GetUniformLocation(pointProgram_, "uMaxRange");
  uPointColorMode_ = gl::GetUniformLocation(pointProgram_, "uColorMode");
  uPointHeightLow_ = gl::GetUniformLocation(pointProgram_, "uHeightLow");
  uPointHeightSpan_ = gl::GetUniformLocation(pointProgram_, "uHeightSpan");
  uPointBrightness_ = gl::GetUniformLocation(pointProgram_, "uBrightness");
  uPointSaturation_ = gl::GetUniformLocation(pointProgram_, "uSaturation");
  uPointFootprint_ = gl::GetUniformLocation(pointProgram_, "uFootprint");
  uPointSizeFactor_ = gl::GetUniformLocation(pointProgram_, "uSizeFactor");
  uPointMaxHeight_ = gl::GetUniformLocation(pointProgram_, "uMaxHeight");
  uLineMvp_ = gl::GetUniformLocation(lineProgram_, "uMvp");
  uLineColor_ = gl::GetUniformLocation(lineProgram_, "uColor");
  gl::GenVertexArrays(1, &lineVao_);
  gl::GenBuffers(1, &lineVbo_);
  gl::BindVertexArray(lineVao_);
  gl::BindBuffer(GL_ARRAY_BUFFER, lineVbo_);
  gl::EnableVertexAttribArray(0);
  gl::VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  gl::BindVertexArray(0);
  setUp(nullptr);
  return true;
}

void Viewer::clear() {
  for (Chunk &chunk : keyframes_) {
    gl::DeleteVertexArrays(1, &chunk.vao);
    gl::DeleteBuffers(3, chunk.buffers);
  }
  keyframes_.clear();
  pointCount_ = 0;
  trail_.clear();
  hasLive_ = false;
  fitted_ = false;
  markersDirty_ = true;
  setUp(nullptr);
}

void Viewer::setUp(const std::array<float, 3> *up) {
  Vec3 from = up ? Vec3{(*up)[0], (*up)[1], (*up)[2]}.normalized() : Vec3{0, -1, 0};
  if (from.length() < 0.5f) from = {0, -1, 0};
  meta_.up = {from.x, from.y, from.z};
  rotation_ = rotationBetween(from, {0, 1, 0});
  if (!keyframes_.empty()) {
    updateBounds();
    fitView();
  }
}

void Viewer::setIntrinsics(const std::array<float, 4> &intrinsics, int width, int height) {
  meta_.intrinsics = intrinsics;
  if (width > 0 && height > 0) {
    meta_.width = width;
    meta_.height = height;
  }
}

void Viewer::addKeyframe(scan::Keyframe keyframe) {
  Chunk chunk;
  chunk.data = std::move(keyframe);
  const scan::Keyframe &data = chunk.data;
  gl::GenVertexArrays(1, &chunk.vao);
  gl::GenBuffers(3, chunk.buffers);
  gl::BindVertexArray(chunk.vao);
  gl::BindBuffer(GL_ARRAY_BUFFER, chunk.buffers[0]);
  gl::BufferData(GL_ARRAY_BUFFER, data.xyz.size() * sizeof(float), data.xyz.data(), GL_STATIC_DRAW);
  gl::EnableVertexAttribArray(0);
  gl::VertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
  gl::BindBuffer(GL_ARRAY_BUFFER, chunk.buffers[1]);
  gl::BufferData(GL_ARRAY_BUFFER, data.rgb.size(), data.rgb.data(), GL_STATIC_DRAW);
  gl::EnableVertexAttribArray(1);
  gl::VertexAttribPointer(1, 3, GL_UNSIGNED_BYTE, GL_TRUE, 0, nullptr);
  gl::BindBuffer(GL_ARRAY_BUFFER, chunk.buffers[2]);
  gl::BufferData(GL_ARRAY_BUFFER, data.conf.size(), data.conf.data(), GL_STATIC_DRAW);
  gl::EnableVertexAttribArray(2);
  gl::VertexAttribPointer(2, 1, GL_UNSIGNED_BYTE, GL_TRUE, 0, nullptr);
  gl::BindVertexArray(0);

  pointCount_ += data.count();
  keyframes_.push_back(std::move(chunk));
  updateBounds();
  markersDirty_ = true;
  if (!fitted_ && keyframes_.size() >= 8) {
    fitView();
    fitted_ = true;
  }
}

void Viewer::setLivePose(const std::array<float, 16> &pose) {
  livePose_ = pose;
  hasLive_ = true;
  if (trail_.size() < kMaxTrail * 3) {
    trail_.insert(trail_.end(), {pose[3], pose[7], pose[11]});
  }
  markersDirty_ = true;
}

std::vector<const scan::Keyframe *> Viewer::keyframes() const {
  std::vector<const scan::Keyframe *> out;
  out.reserve(keyframes_.size());
  for (const Chunk &chunk : keyframes_) out.push_back(&chunk.data);
  return out;
}

/** Robust centre and radius from a sample of points, so a few far outliers are ignored. */
void Viewer::updateBounds() {
  if (keyframes_.empty()) return;
  const size_t budget = 4000;
  size_t perKeyframe = std::max<size_t>(1, budget / keyframes_.size());
  std::vector<Vec3> sample;
  for (const Chunk &chunk : keyframes_) {
    size_t count = chunk.data.count();
    size_t step = std::max<size_t>(1, count / perKeyframe);
    for (size_t i = 0; i < count; i += step) {
      const float *p = &chunk.data.xyz[i * 3];
      sample.push_back(rotate(rotation_, {p[0], p[1], p[2]}));
    }
  }
  if (sample.empty()) return;
  std::vector<float> xs, ys, zs;
  for (const Vec3 &p : sample) {
    xs.push_back(p.x);
    ys.push_back(p.y);
    zs.push_back(p.z);
  }
  center_ = {median(xs), median(ys), median(zs)};
  std::vector<float> distances;
  for (const Vec3 &p : sample) distances.push_back((p - center_).length());
  size_t index = std::min(distances.size() - 1, (size_t) (distances.size() * 0.85));
  std::nth_element(distances.begin(), distances.begin() + index, distances.end());
  scale_ = std::max(1e-3f, distances[index]);
  // Height range of the scene, ignoring the top and bottom 2% as outliers.
  size_t low = ys.size() / 50, high = ys.size() - 1 - ys.size() / 50;
  std::nth_element(ys.begin(), ys.begin() + low, ys.end());
  heightLow_ = ys[low];
  std::nth_element(ys.begin(), ys.begin() + high, ys.end());
  heightHigh_ = ys[high];
}

float Viewer::minHeight() const {
  if (cutFloor <= 0.001f) return -1e30f;
  return heightLow_ + (heightHigh_ - heightLow_) * cutFloor;
}

float Viewer::maxHeight() const {
  if (cutHeight >= 0.999f) return 1e30f;
  return heightLow_ + (heightHigh_ - heightLow_) * cutHeight;
}

void Viewer::appendFrustum(std::vector<float> &out, const std::array<float, 16> &pose,
                           float depth) const {
  const auto &k = meta_.intrinsics;
  auto world = [&](float u, float v, float z) {
    Vec3 c{(u - k[2]) / k[0] * z, (v - k[3]) / k[1] * z, z};
    return Vec3{pose[0] * c.x + pose[1] * c.y + pose[2] * c.z + pose[3],
                pose[4] * c.x + pose[5] * c.y + pose[6] * c.z + pose[7],
                pose[8] * c.x + pose[9] * c.y + pose[10] * c.z + pose[11]};
  };
  Vec3 origin{pose[3], pose[7], pose[11]};
  float w = (float) meta_.width, h = (float) meta_.height;
  Vec3 corners[4] = {world(0, 0, depth), world(w, 0, depth), world(w, h, depth), world(0, h, depth)};
  auto push = [&](const Vec3 &p) { out.insert(out.end(), {p.x, p.y, p.z}); };
  for (int i = 0; i < 4; i++) {
    push(origin);
    push(corners[i]);
    push(corners[i]);
    push(corners[(i + 1) % 4]);
  }
}

void Viewer::rebuildMarkers() {
  std::vector<float> vertices;
  for (const Chunk &chunk : keyframes_) {
    appendFrustum(vertices, chunk.data.pose, scale_ * 0.04f * cameraSize);
  }
  cameraVertices_ = (int) (vertices.size() / 3);
  if (hasLive_) appendFrustum(vertices, livePose_, scale_ * 0.09f * cameraSize);
  builtCameraSize_ = cameraSize;
  liveVertices_ = (int) (vertices.size() / 3) - cameraVertices_;
  vertices.insert(vertices.end(), trail_.begin(), trail_.end());
  trailVertices_ = (int) (trail_.size() / 3);
  gl::BindBuffer(GL_ARRAY_BUFFER, lineVbo_);
  gl::BufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_DYNAMIC_DRAW);
  markersDirty_ = false;
}

// -- navigation ---------------------------------------------------------------

void Viewer::fitView() {
  target_ = center_;
  eye_ = center_ + Vec3{0.55f, 0.6f, 1.0f}.normalized() * (scale_ * 2.4f);
}

void Viewer::topView() {
  target_ = center_;
  eye_ = center_ + Vec3{0, 1, 0.001f}.normalized() * (scale_ * 2.4f);
}

void Viewer::orbit(float dx, float dy) {
  follow = false;
  Vec3 offset = eye_ - target_;
  float radius = std::max(offset.length(), 1e-6f);
  float theta = std::atan2(offset.x, offset.z);
  float phi = std::acos(std::clamp(offset.y / radius, -1.0f, 1.0f));
  theta -= dx * 0.005f;
  phi = std::clamp(phi - dy * 0.005f, 0.02f, 3.12159f);
  eye_ = target_ + Vec3{std::sin(phi) * std::sin(theta), std::cos(phi),
                        std::sin(phi) * std::cos(theta)} * radius;
}

void Viewer::pan(float dx, float dy) {
  follow = false;
  Vec3 forward = (target_ - eye_).normalized();
  Vec3 right = forward.cross({0, 1, 0}).normalized();
  if (right.length() < 0.5f) right = {1, 0, 0};
  Vec3 up = right.cross(forward);
  float perPixel = 2 * (eye_ - target_).length() * std::tan(fovRadians() / 2) / (float) viewportHeight_;
  Vec3 shift = right * (-dx * perPixel) + up * (dy * perPixel);
  eye_ = eye_ + shift;
  target_ = target_ + shift;
}

void Viewer::zoom(float steps) {
  follow = false;
  Vec3 offset = eye_ - target_;
  float factor = std::pow(0.88f, steps);
  float radius = std::clamp(offset.length() * factor, scale_ * 0.01f, scale_ * 100.0f);
  eye_ = target_ + offset.normalized() * radius;
}

void Viewer::fly(float right, float up, float forward, float dt, bool boost) {
  if (right == 0 && up == 0 && forward == 0) return;
  follow = false;
  Vec3 f = (target_ - eye_).normalized();
  Vec3 r = f.cross({0, 1, 0}).normalized();
  if (r.length() < 0.5f) r = {1, 0, 0};
  Vec3 u{0, 1, 0};
  Vec3 step = (r * right + u * up + f * forward) * (scale_ * 0.9f * flySpeed * (boost ? 3.0f : 1.0f) * dt);
  eye_ = eye_ + step;
  target_ = target_ + step;
}

void Viewer::applyFollow(float dt) {
  if (!follow || !hasLive_) return;
  Vec3 position = rotate(rotation_, {livePose_[3], livePose_[7], livePose_[11]});
  Vec3 forward = rotate(rotation_, {livePose_[2], livePose_[6], livePose_[10]}).normalized();
  Vec3 wantedTarget = position + forward * (scale_ * 0.5f);
  Vec3 wantedEye = position - forward * (scale_ * 0.45f) + Vec3{0, scale_ * 0.25f, 0};
  float blend = 1 - std::exp(-dt * 3);
  target_ = target_ + (wantedTarget - target_) * blend;
  eye_ = eye_ + (wantedEye - eye_) * blend;
}

void Viewer::viewProjection(float view[16], float projection[16]) const {
  lookAt(eye_, target_, view);
  perspective(fovRadians(), (float) viewportWidth_ / (float) viewportHeight_, scale_ * 0.002f,
              scale_ * 400.0f, projection);
}

bool Viewer::focusAt(float px, float py) {
  if (keyframes_.empty()) return false;
  // Ray through the pixel, in the viewer's world frame.
  Vec3 f = (target_ - eye_).normalized();
  Vec3 r = f.cross({0, 1, 0}).normalized();
  if (r.length() < 0.5f) r = {1, 0, 0};
  Vec3 u = r.cross(f);
  float tanHalf = std::tan(fovRadians() / 2);
  float ndcX = (2 * px / (float) viewportWidth_ - 1) * tanHalf * (float) viewportWidth_ /
               (float) viewportHeight_;
  float ndcY = (1 - 2 * py / (float) viewportHeight_) * tanHalf;
  Vec3 direction = (f + r * ndcX + u * ndcY).normalized();
  // Accept points within about six pixels of the ray; take the nearest one.
  float tolerance = 6.0f * 2 * tanHalf / (float) viewportHeight_;
  float best = 1e30f;
  const float limit = maxHeight(), floorLimit = minHeight();
  Vec3 hit;
  for (const Chunk &chunk : keyframes_) {
    const scan::Keyframe &data = chunk.data;
    for (size_t i = 0; i < data.count(); i++) {
      if (data.conf[i] < minConfidence) continue;
      const float *p = &data.xyz[i * 3];
      Vec3 world = rotate(rotation_, {p[0], p[1], p[2]});
      if (world.y > limit || world.y < floorLimit) continue;
      Vec3 offset = world - eye_;
      float along = offset.dot(direction);
      if (along <= 0 || along >= best) continue;
      float perpendicular2 = offset.dot(offset) - along * along;
      float allowed = along * tolerance;
      if (perpendicular2 <= allowed * allowed) {
        best = along;
        hit = eye_ + offset;
      }
    }
  }
  if (best >= 1e30f) return false;
  follow = false;
  target_ = hit;
  return true;
}

// -- drawing ------------------------------------------------------------------

void Viewer::render(int x, int y, int width, int height, float dt) {
  viewportWidth_ = std::max(1, width);
  viewportHeight_ = std::max(1, height);
  applyFollow(dt);
  if (markersDirty_ || builtCameraSize_ != cameraSize) rebuildMarkers();

  float view[16], projection[16], model[16], mv[16], mvp[16];
  viewProjection(view, projection);
  fromRotation(rotation_, model);
  multiply(view, model, mv);
  multiply(projection, mv, mvp);

  glViewport(x, y, viewportWidth_, viewportHeight_);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_LESS);
  glDisable(GL_BLEND);
  glDisable(GL_CULL_FACE);
  glDisable(GL_SCISSOR_TEST);
  glEnable(GL_PROGRAM_POINT_SIZE);

  gl::UseProgram(pointProgram_);
  gl::UniformMatrix4fv(uPointMv_, 1, GL_FALSE, mv);
  gl::UniformMatrix4fv(uPointProj_, 1, GL_FALSE, projection);
  gl::Uniform1f(uPointSize_, scale_ * 0.004f * pointSize);
  gl::Uniform1f(uPointMinConf_, (float) minConfidence / 255.0f);
  gl::Uniform1f(uPointViewport_, (float) viewportHeight_ * 0.5f);
  gl::Uniform3f(uPointUp_, rotation_[3], rotation_[4], rotation_[5]);
  gl::Uniform1f(uPointMaxHeight_, maxHeight());
  gl::Uniform1f(uPointMinHeight_, minHeight());
  gl::Uniform1f(uPointMaxRange_, maxRange >= kRangeOff ? 1e30f : maxRange * scale_);
  gl::Uniform1f(uPointColorMode_, (float) colorMode);
  gl::Uniform1f(uPointHeightLow_, heightLow_);
  gl::Uniform1f(uPointHeightSpan_, heightHigh_ - heightLow_);
  gl::Uniform1f(uPointBrightness_, brightness);
  gl::Uniform1f(uPointSaturation_, saturation);
  gl::Uniform1f(uPointSizeFactor_, pointSize);
  for (const Chunk &chunk : keyframes_) {
    const scan::Keyframe &data = chunk.data;
    gl::Uniform3f(uPointOrigin_, data.pose[3], data.pose[7], data.pose[11]);
    gl::Uniform1f(uPointFootprint_, data.footprint);
    gl::BindVertexArray(chunk.vao);
    glDrawArrays(GL_POINTS, 0, (GLsizei) data.count());
  }

  gl::UseProgram(lineProgram_);
  gl::UniformMatrix4fv(uLineMvp_, 1, GL_FALSE, mvp);
  gl::BindVertexArray(lineVao_);
  if (showCameras) {
    gl::Uniform4f(uLineColor_, 0.49f, 0.83f, 0.99f, 1.0f);
    glDrawArrays(GL_LINES, 0, cameraVertices_);
    gl::Uniform4f(uLineColor_, 0.96f, 0.45f, 0.71f, 1.0f);
    glDrawArrays(GL_LINE_STRIP, cameraVertices_ + liveVertices_, trailVertices_);
    gl::Uniform4f(uLineColor_, 0.98f, 0.75f, 0.14f, 1.0f);
    glDrawArrays(GL_LINES, cameraVertices_, liveVertices_);
  }
  gl::BindVertexArray(0);
  gl::UseProgram(0);
  glDisable(GL_PROGRAM_POINT_SIZE);
  glDisable(GL_DEPTH_TEST);
}

// Small shared helpers: UTF-8/UTF-16 conversion and file IO.
#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

inline std::wstring widen(const std::string &text) {
  if (text.empty()) return {};
  int size = MultiByteToWideChar(CP_UTF8, 0, text.data(), (int) text.size(), nullptr, 0);
  std::wstring wide(size, L'\0');
  MultiByteToWideChar(CP_UTF8, 0, text.data(), (int) text.size(), wide.data(), size);
  return wide;
}

inline std::string narrow(const std::wstring &wide) {
  if (wide.empty()) return {};
  int size = WideCharToMultiByte(CP_UTF8, 0, wide.data(), (int) wide.size(), nullptr, 0,
                                 nullptr, nullptr);
  std::string text(size, '\0');
  WideCharToMultiByte(CP_UTF8, 0, wide.data(), (int) wide.size(), text.data(), size, nullptr,
                      nullptr);
  return text;
}

/** Read a whole file (path is UTF-8). Returns false if it cannot be read. */
inline bool readFile(const std::string &path, std::string &out) {
  FILE *file = _wfopen(widen(path).c_str(), L"rb");
  if (!file) return false;
  out.clear();
  char buffer[65536];
  size_t n;
  while ((n = fread(buffer, 1, sizeof(buffer), file)) > 0) out.append(buffer, n);
  bool ok = !ferror(file);
  fclose(file);
  return ok;
}

inline bool writeFile(const std::string &path, const void *data, size_t size) {
  FILE *file = _wfopen(widen(path).c_str(), L"wb");
  if (!file) return false;
  bool ok = fwrite(data, 1, size, file) == size;
  return fclose(file) == 0 && ok;
}

inline bool writeFile(const std::string &path, const std::string &data) {
  return writeFile(path, data.data(), data.size());
}

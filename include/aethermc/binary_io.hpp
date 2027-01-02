#ifndef AETHERMC_BINARY_IO_HPP
#define AETHERMC_BINARY_IO_HPP

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace aethermc {
namespace detail {

static_assert(sizeof(double) == 8, "AetherMC binary formats require 64-bit IEEE-754 double.");

inline bool host_is_little_endian() {
  uint16_t v = 1;
  uint8_t b = 0;
  std::memcpy(&b, &v, 1);
  return b == 1;
}

inline uint32_t bswap32(uint32_t x) {
  return ((x & 0x000000FFu) << 24) |
         ((x & 0x0000FF00u) << 8) |
         ((x & 0x00FF0000u) >> 8) |
         ((x & 0xFF000000u) >> 24);
}

inline uint64_t bswap64(uint64_t x) {
  return ((x & 0x00000000000000FFull) << 56) |
         ((x & 0x000000000000FF00ull) << 40) |
         ((x & 0x0000000000FF0000ull) << 24) |
         ((x & 0x00000000FF000000ull) << 8) |
         ((x & 0x000000FF00000000ull) >> 8) |
         ((x & 0x0000FF0000000000ull) >> 24) |
         ((x & 0x00FF000000000000ull) >> 40) |
         ((x & 0xFF00000000000000ull) >> 56);
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a != 0 && b > (std::numeric_limits<uint64_t>::max)() / a) return false;
  out = a * b;
  return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
  if (a > (std::numeric_limits<uint64_t>::max)() - b) return false;
  out = a + b;
  return true;
}

inline bool stream_file_size(std::ifstream& in, uint64_t& size_out) {
  in.seekg(0, std::ios::end);
  if (!in) return false;
  std::streampos end_pos = in.tellg();
  if (end_pos < 0) return false;
  size_out = static_cast<uint64_t>(end_pos);
  in.seekg(0, std::ios::beg);
  return static_cast<bool>(in);
}

inline void write_u8(std::ofstream& out, uint8_t v) {
  out.write(reinterpret_cast<const char*>(&v), 1);
}

inline void write_u32_le(std::ofstream& out, uint32_t v) {
  uint8_t buf[4] = {
      static_cast<uint8_t>(v & 0xFFu),
      static_cast<uint8_t>((v >> 8) & 0xFFu),
      static_cast<uint8_t>((v >> 16) & 0xFFu),
      static_cast<uint8_t>((v >> 24) & 0xFFu),
  };
  out.write(reinterpret_cast<const char*>(buf), 4);
}

inline void write_i32_le(std::ofstream& out, int32_t v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  write_u32_le(out, u);
}

inline bool read_u8(std::ifstream& in, uint8_t& v) {
  return static_cast<bool>(in.read(reinterpret_cast<char*>(&v), 1));
}

inline bool read_u32_le(std::ifstream& in, uint32_t& v) {
  uint8_t buf[4] = {};
  if (!in.read(reinterpret_cast<char*>(buf), 4)) return false;
  v = static_cast<uint32_t>(buf[0]) |
      (static_cast<uint32_t>(buf[1]) << 8) |
      (static_cast<uint32_t>(buf[2]) << 16) |
      (static_cast<uint32_t>(buf[3]) << 24);
  return true;
}

inline bool read_i32_le(std::ifstream& in, int32_t& v) {
  uint32_t u = 0;
  if (!read_u32_le(in, u)) return false;
  std::memcpy(&v, &u, 4);
  return true;
}

inline bool write_i32_le_array(std::ofstream& out, const int32_t* data, size_t count) {
  if (count == 0) return true;
  if (host_is_little_endian()) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * 4));
    return static_cast<bool>(out);
  }
  constexpr size_t CHUNK = 4096;
  uint32_t buf[CHUNK];
  size_t pos = 0;
  while (pos < count) {
    size_t n = (count - pos < CHUNK) ? (count - pos) : CHUNK;
    for (size_t i = 0; i < n; ++i) {
      uint32_t u = 0;
      std::memcpy(&u, &data[pos + i], 4);
      buf[i] = bswap32(u);
    }
    out.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(n * 4));
    if (!out) return false;
    pos += n;
  }
  return true;
}

inline bool write_f64_le_array(std::ofstream& out, const double* data, size_t count) {
  if (count == 0) return true;
  if (host_is_little_endian()) {
    out.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(count * 8));
    return static_cast<bool>(out);
  }
  constexpr size_t CHUNK = 4096;
  uint64_t buf[CHUNK];
  size_t pos = 0;
  while (pos < count) {
    size_t n = (count - pos < CHUNK) ? (count - pos) : CHUNK;
    for (size_t i = 0; i < n; ++i) {
      uint64_t u = 0;
      std::memcpy(&u, &data[pos + i], 8);
      buf[i] = bswap64(u);
    }
    out.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(n * 8));
    if (!out) return false;
    pos += n;
  }
  return true;
}

inline bool read_i32_le_array(std::ifstream& in, int32_t* data, size_t count) {
  if (count == 0) return true;
  if (!in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * 4))) {
    return false;
  }
  if (!host_is_little_endian()) {
    for (size_t i = 0; i < count; ++i) {
      uint32_t u = 0;
      std::memcpy(&u, &data[i], 4);
      u = bswap32(u);
      std::memcpy(&data[i], &u, 4);
    }
  }
  return true;
}

inline bool read_f64_le_array(std::ifstream& in, double* data, size_t count) {
  if (count == 0) return true;
  if (!in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(count * 8))) {
    return false;
  }
  if (!host_is_little_endian()) {
    for (size_t i = 0; i < count; ++i) {
      uint64_t u = 0;
      std::memcpy(&u, &data[i], 8);
      u = bswap64(u);
      std::memcpy(&data[i], &u, 8);
    }
  }
  return true;
}

} // namespace detail
} // namespace aethermc

#endif // AETHERMC_BINARY_IO_HPP

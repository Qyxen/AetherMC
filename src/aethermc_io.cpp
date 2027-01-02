#include "aethermc/aethermc.hpp"
#include "aethermc/binary_io.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>

#ifdef AETHERMC_HAS_HDF5
#include <hdf5.h>
#endif

namespace aethermc {

namespace {

constexpr char AMC_MAGIC[8] = {'A', 'E', 'T', 'H', 'E', 'R', 'M', 'C'};
constexpr uint32_t AMC_VERSION = 1;
constexpr uint32_t AMC_VERSION_V2 = 2;
constexpr uint64_t AMC_V2_PATCH_BYTES = 136;

inline std::string to_lower_str(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
  return s;
}

inline std::string trim_str(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return s.substr(a, b - a);
}

} // namespace

// =============================================================================
// .amc Compact Binary Format (Zero Dependencies, Exact FP64)
// =============================================================================

bool save_amc(const std::string& filename, const MeshInput& input) {
  const bool has_patches = !input.analytic_patches.empty();
  if ((input.vertices.size() % 3) != 0 ||
      (input.triangles.size() % 3) != 0 ||
      (!has_patches && (input.vertices.empty() || input.triangles.empty())) ||
      (!input.triangles.empty() && input.vertices.empty()) ||
      input.volumes.empty() || input.surfaces.empty()) {
    return false;
  }
  const size_t nv_sz = input.vertices.size() / 3;
  const size_t nt_sz = input.triangles.size() / 3;
  if (input.tri_surf_idx.size() != nt_sz) return false;

  constexpr size_t MAX_IDX_3 = static_cast<size_t>((std::numeric_limits<int32_t>::max)() / 3);
  constexpr size_t MAX_I32 = static_cast<size_t>((std::numeric_limits<int32_t>::max)());
  if (nv_sz > MAX_IDX_3 || nt_sz > MAX_IDX_3 ||
      input.volumes.size() > MAX_I32 || input.surfaces.size() > MAX_I32 ||
      input.analytic_patches.size() > MAX_I32) {
    return false;
  }

  std::ofstream out(filename, std::ios::binary);
  if (!out) return false;

  const uint32_t ver = has_patches ? AMC_VERSION_V2 : AMC_VERSION;
  int32_t n_verts = static_cast<int32_t>(nv_sz);
  int32_t n_tris = static_cast<int32_t>(nt_sz);
  int32_t n_vols = static_cast<int32_t>(input.volumes.size());
  int32_t n_surfs = static_cast<int32_t>(input.surfaces.size());

  out.write(AMC_MAGIC, 8);
  detail::write_u32_le(out, ver);
  detail::write_i32_le(out, n_verts);
  detail::write_i32_le(out, n_tris);
  detail::write_i32_le(out, n_vols);
  detail::write_i32_le(out, n_surfs);
  if (!out) return false;

  if (!detail::write_f64_le_array(out, input.vertices.data(), input.vertices.size())) return false;
  if (!detail::write_i32_le_array(out, input.triangles.data(), input.triangles.size())) return false;
  if (!detail::write_i32_le_array(out, input.tri_surf_idx.data(), input.tri_surf_idx.size())) return false;

  for (const auto& v : input.volumes) {
    if (v.material.size() > (std::numeric_limits<uint32_t>::max)()) return false;
    uint8_t is_ic = v.is_implicit_complement ? 1 : 0;
    uint8_t is_gy = v.is_graveyard ? 1 : 0;
    uint32_t mlen = static_cast<uint32_t>(v.material.size());
    detail::write_i32_le(out, v.global_id);
    detail::write_u8(out, is_ic);
    detail::write_u8(out, is_gy);
    detail::write_u32_le(out, mlen);
    if (mlen > 0) out.write(v.material.data(), static_cast<std::streamsize>(mlen));
    if (!out) return false;
  }

  for (const auto& s : input.surfaces) {
    uint8_t bc = static_cast<uint8_t>(s.bc);
    detail::write_i32_le(out, s.global_id);
    detail::write_i32_le(out, s.fwd_vol_idx);
    detail::write_i32_le(out, s.bwd_vol_idx);
    detail::write_u8(out, bc);
    if (!out) return false;
  }

  if (has_patches) {
    uint32_t n_patches = static_cast<uint32_t>(input.analytic_patches.size());
    detail::write_u32_le(out, n_patches);
    for (const auto& p : input.analytic_patches) {
      detail::write_i32_le(out, p.surf_idx);
      detail::write_u8(out, static_cast<uint8_t>(p.kind));
      detail::write_u8(out, p.has_caps ? 1 : 0);
      detail::write_u8(out, p.has_sector ? 1 : 0);
      detail::write_u8(out, 0);
      detail::write_f64_le_array(out, &p.sign_fwd, 1);
      detail::write_f64_le_array(out, p.p0, 3);
      detail::write_f64_le_array(out, p.ax, 3);
      detail::write_f64_le_array(out, &p.r, 1);
      detail::write_f64_le_array(out, &p.r_in, 1);
      detail::write_f64_le_array(out, &p.len, 1);
      detail::write_f64_le_array(out, p.sec_n0, 3);
      detail::write_f64_le_array(out, p.sec_n1, 3);
      if (!out) return false;
    }
  }

  return static_cast<bool>(out);
}

bool load_amc(const std::string& filename, MeshInput& out, double length_multiplier) {
  if (!std::isfinite(length_multiplier) || length_multiplier <= 0.0) return false;

  std::ifstream in(filename, std::ios::binary);
  if (!in) return false;

  uint64_t file_size = 0;
  if (!detail::stream_file_size(in, file_size) || file_size < 28) return false;

  char magic[8];
  uint32_t ver = 0;
  in.read(magic, 8);
  if (!in || std::memcmp(magic, AMC_MAGIC, 8) != 0) return false;
  if (!detail::read_u32_le(in, ver) || (ver != AMC_VERSION && ver != AMC_VERSION_V2)) return false;

  int32_t n_verts = 0, n_tris = 0, n_vols = 0, n_surfs = 0;
  if (!detail::read_i32_le(in, n_verts) || !detail::read_i32_le(in, n_tris) ||
      !detail::read_i32_le(in, n_vols) || !detail::read_i32_le(in, n_surfs)) {
    return false;
  }
  constexpr int32_t MAX_IDX_3 = (std::numeric_limits<int32_t>::max)() / 3;
  if (n_vols <= 0 || n_surfs <= 0 || n_verts < 0 || n_tris < 0 ||
      n_verts > MAX_IDX_3 || n_tris > MAX_IDX_3 ||
      (ver == AMC_VERSION && (n_verts == 0 || n_tris == 0)) ||
      (n_tris > 0 && n_verts == 0)) {
    return false;
  }

  // Validate required fixed payload size against remaining file bytes before allocating
  uint64_t vert_bytes = 0, tri_bytes = 0, tsurf_bytes = 0, vol_hdr_bytes = 0, surf_bytes = 0;
  uint64_t min_bytes = (ver == AMC_VERSION_V2) ? 32 : 28;
  if (!detail::checked_mul_u64(static_cast<uint64_t>(n_verts), 24, vert_bytes) ||
      !detail::checked_mul_u64(static_cast<uint64_t>(n_tris), 12, tri_bytes) ||
      !detail::checked_mul_u64(static_cast<uint64_t>(n_tris), 4, tsurf_bytes) ||
      !detail::checked_mul_u64(static_cast<uint64_t>(n_vols), 10, vol_hdr_bytes) ||
      !detail::checked_mul_u64(static_cast<uint64_t>(n_surfs), 13, surf_bytes) ||
      !detail::checked_add_u64(min_bytes, vert_bytes, min_bytes) ||
      !detail::checked_add_u64(min_bytes, tri_bytes, min_bytes) ||
      !detail::checked_add_u64(min_bytes, tsurf_bytes, min_bytes) ||
      !detail::checked_add_u64(min_bytes, vol_hdr_bytes, min_bytes) ||
      !detail::checked_add_u64(min_bytes, surf_bytes, min_bytes) ||
      min_bytes > file_size) {
    return false;
  }

  uint64_t rem_tail_bytes = file_size - min_bytes;

  out = MeshInput{};
  out.vertices.resize(static_cast<size_t>(n_verts) * 3);
  out.triangles.resize(static_cast<size_t>(n_tris) * 3);
  out.tri_surf_idx.resize(static_cast<size_t>(n_tris));
  out.volumes.resize(static_cast<size_t>(n_vols));
  out.surfaces.resize(static_cast<size_t>(n_surfs));

  if (!detail::read_f64_le_array(in, out.vertices.data(), out.vertices.size()) ||
      !detail::read_i32_le_array(in, out.triangles.data(), out.triangles.size()) ||
      !detail::read_i32_le_array(in, out.tri_surf_idx.data(), out.tri_surf_idx.size())) {
    out = MeshInput{};
    return false;
  }

  for (double& c : out.vertices) {
    c *= length_multiplier;
    if (!std::isfinite(c)) {
      out = MeshInput{};
      return false;
    }
  }
  for (int32_t v_idx : out.triangles) {
    if (v_idx < 0 || v_idx >= n_verts) {
      out = MeshInput{};
      return false;
    }
  }
  for (int32_t s_idx : out.tri_surf_idx) {
    if (s_idx < 0 || s_idx >= n_surfs) {
      out = MeshInput{};
      return false;
    }
  }

  for (int32_t i = 0; i < n_vols; ++i) {
    uint8_t is_ic = 0, is_gy = 0;
    uint32_t mlen = 0;
    if (!detail::read_i32_le(in, out.volumes[i].global_id) ||
        !detail::read_u8(in, is_ic) ||
        !detail::read_u8(in, is_gy) ||
        !detail::read_u32_le(in, mlen) ||
        static_cast<uint64_t>(mlen) > rem_tail_bytes) {
      out = MeshInput{};
      return false;
    }
    rem_tail_bytes -= static_cast<uint64_t>(mlen);
    out.volumes[i].is_implicit_complement = (is_ic != 0);
    out.volumes[i].is_graveyard = (is_gy != 0);
    if (mlen > 0) {
      out.volumes[i].material.resize(mlen);
      if (!in.read(&out.volumes[i].material[0], static_cast<std::streamsize>(mlen))) {
        out = MeshInput{};
        return false;
      }
    }
  }

  for (int32_t i = 0; i < n_surfs; ++i) {
    uint8_t bc = 0;
    if (!detail::read_i32_le(in, out.surfaces[i].global_id) ||
        !detail::read_i32_le(in, out.surfaces[i].fwd_vol_idx) ||
        !detail::read_i32_le(in, out.surfaces[i].bwd_vol_idx) ||
        !detail::read_u8(in, bc)) {
      out = MeshInput{};
      return false;
    }
    if (out.surfaces[i].fwd_vol_idx < -1 || out.surfaces[i].fwd_vol_idx >= n_vols ||
        out.surfaces[i].bwd_vol_idx < -1 || out.surfaces[i].bwd_vol_idx >= n_vols ||
        bc > static_cast<uint8_t>(BoundaryCondition::REFLECTIVE)) {
      out = MeshInput{};
      return false;
    }
    out.surfaces[i].bc = static_cast<BoundaryCondition>(bc);
  }

  if (ver == AMC_VERSION) {
    if (rem_tail_bytes != 0) {
      out = MeshInput{};
      return false;
    }
  } else {
    uint32_t n_patches = 0;
    if (!detail::read_u32_le(in, n_patches)) {
      out = MeshInput{};
      return false;
    }
    uint64_t patch_bytes = 0;
    if (n_patches == 0 && n_tris == 0) {
      out = MeshInput{};
      return false;
    }
    if (!detail::checked_mul_u64(n_patches, AMC_V2_PATCH_BYTES, patch_bytes) ||
        patch_bytes != rem_tail_bytes) {
      out = MeshInput{};
      return false;
    }
    out.analytic_patches.resize(n_patches);
    for (uint32_t i = 0; i < n_patches; ++i) {
      AnalyticPatchMeta& p = out.analytic_patches[i];
      uint8_t kind = 0, hc = 0, hs = 0, pad = 0;
      if (!detail::read_i32_le(in, p.surf_idx) ||
          !detail::read_u8(in, kind) ||
          !detail::read_u8(in, hc) ||
          !detail::read_u8(in, hs) ||
          !detail::read_u8(in, pad) ||
          !detail::read_f64_le_array(in, &p.sign_fwd, 1) ||
          !detail::read_f64_le_array(in, p.p0, 3) ||
          !detail::read_f64_le_array(in, p.ax, 3) ||
          !detail::read_f64_le_array(in, &p.r, 1) ||
          !detail::read_f64_le_array(in, &p.r_in, 1) ||
          !detail::read_f64_le_array(in, &p.len, 1) ||
          !detail::read_f64_le_array(in, p.sec_n0, 3) ||
          !detail::read_f64_le_array(in, p.sec_n1, 3)) {
        out = MeshInput{};
        return false;
      }
      if (p.surf_idx < 0 || p.surf_idx >= n_surfs ||
          kind < static_cast<uint8_t>(AnalyticKind::SPHERE) ||
          kind > static_cast<uint8_t>(AnalyticKind::DISK)) {
        out = MeshInput{};
        return false;
      }
      p.kind = static_cast<AnalyticKind>(kind);
      p.has_caps = (hc != 0);
      p.has_sector = (hs != 0);

      auto check_finite3 = [](const double a[3]) {
        return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]);
      };
      if (!std::isfinite(p.sign_fwd) || !check_finite3(p.p0) || !check_finite3(p.ax) ||
          !std::isfinite(p.r) || !std::isfinite(p.r_in) || !std::isfinite(p.len) ||
          !check_finite3(p.sec_n0) || !check_finite3(p.sec_n1)) {
        out = MeshInput{};
        return false;
      }
      if (length_multiplier != 1.0) {
        for (int a = 0; a < 3; ++a) p.p0[a] *= length_multiplier;
        p.r *= length_multiplier;
        p.r_in *= length_multiplier;
        p.len *= length_multiplier;
        if (p.kind == AnalyticKind::REVOLUTION_Z) {
          for (int a = 0; a < 3; ++a) p.ax[a] *= length_multiplier;
        }
      }
    }
  }

  return static_cast<bool>(in);
}

// =============================================================================
// Pure-HDF5 .h5m Reader (Zero MOAB / Zero DAGMC!)
// =============================================================================

#ifdef AETHERMC_HAS_HDF5

namespace {

constexpr int64_t MHDF_SET_RANGE_BIT = 0x08;

bool h5_exists(hid_t loc, const char* path) {
  // Check step by step to avoid HDF5 error stack noise on missing nested paths
  std::string p(path);
  size_t pos = 0;
  while (true) {
    size_t next = p.find('/', pos);
    std::string sub = (next == std::string::npos) ? p : p.substr(0, next);
    if (!sub.empty()) {
      htri_t ex = H5Lexists(loc, sub.c_str(), H5P_DEFAULT);
      if (ex <= 0) return false;
    }
    if (next == std::string::npos) break;
    pos = next + 1;
  }
  return true;
}

bool h5_read_attr_i64(hid_t obj, const char* name, int64_t& val) {
  if (H5Aexists(obj, name) <= 0) return false;
  hid_t attr = H5Aopen(obj, name, H5P_DEFAULT);
  if (attr < 0) return false;
  herr_t err = H5Aread(attr, H5T_NATIVE_INT64, &val);
  H5Aclose(attr);
  return err >= 0;
}

template <typename T>
bool h5_read_vec(hid_t file, const char* path, hid_t mem_type, std::vector<T>& out, std::vector<hsize_t>* dims_out = nullptr) {
  if (!h5_exists(file, path)) return false;
  hid_t ds = H5Dopen2(file, path, H5P_DEFAULT);
  if (ds < 0) return false;
  hid_t sp = H5Dget_space(ds);
  int nd = H5Sget_simple_extent_ndims(sp);
  std::vector<hsize_t> dims(nd, 0);
  H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
  size_t total = 1;
  for (auto d : dims) total *= static_cast<size_t>(d);
  out.resize(total);
  herr_t err = (total > 0) ? H5Dread(ds, mem_type, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) : 0;
  H5Sclose(sp);
  H5Dclose(ds);
  if (dims_out) *dims_out = dims;
  return err >= 0;
}

std::string decode_fixed_bytes(const char* ptr, size_t nbytes) {
  size_t len = 0;
  while (len < nbytes && ptr[len] != '\0') ++len;
  return trim_str(std::string(ptr, len));
}

bool h5_read_opaque_tag_map(
    hid_t file, const std::string& tag_name, uint64_t sets_start_id,
    std::unordered_map<uint64_t, std::string>& out) {
  // Dense: /tstt/sets/tags/<tag>
  std::string dense_path = "tstt/sets/tags/" + tag_name;
  if (h5_exists(file, dense_path.c_str())) {
    hid_t ds = H5Dopen2(file, dense_path.c_str(), H5P_DEFAULT);
    if (ds >= 0) {
      hid_t tp = H5Dget_type(ds);
      size_t elem_sz = H5Tget_size(tp);
      hid_t sp = H5Dget_space(ds);
      hsize_t n = 0;
      H5Sget_simple_extent_dims(sp, &n, nullptr);
      std::vector<char> buf(static_cast<size_t>(n) * elem_sz);
      if (n > 0 && H5Dread(ds, tp, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()) >= 0) {
        for (hsize_t i = 0; i < n; ++i) {
          std::string s = decode_fixed_bytes(buf.data() + i * elem_sz, elem_sz);
          if (!s.empty()) out[sets_start_id + static_cast<uint64_t>(i)] = s;
        }
      }
      H5Sclose(sp);
      H5Tclose(tp);
      H5Dclose(ds);
    }
  }
  // Sparse: /tstt/tags/<tag>/{id_list, values}
  std::string id_path = "tstt/tags/" + tag_name + "/id_list";
  std::string val_path = "tstt/tags/" + tag_name + "/values";
  if (h5_exists(file, id_path.c_str()) && h5_exists(file, val_path.c_str())) {
    std::vector<uint64_t> ids;
    if (h5_read_vec(file, id_path.c_str(), H5T_NATIVE_UINT64, ids)) {
      hid_t ds = H5Dopen2(file, val_path.c_str(), H5P_DEFAULT);
      if (ds >= 0) {
        hid_t tp = H5Dget_type(ds);
        size_t elem_sz = H5Tget_size(tp);
        std::vector<char> buf(ids.size() * elem_sz);
        if (!ids.empty() && H5Dread(ds, tp, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data()) >= 0) {
          for (size_t i = 0; i < ids.size(); ++i) {
            std::string s = decode_fixed_bytes(buf.data() + i * elem_sz, elem_sz);
            if (!s.empty()) out[ids[i]] = s;
          }
        }
        H5Tclose(tp);
        H5Dclose(ds);
      }
    }
  }
  return !out.empty();
}

void h5_read_i32_tag_map(
    hid_t file, const std::string& tag_name, uint64_t sets_start_id,
    std::unordered_map<uint64_t, int32_t>& out) {
  std::string dense_path = "tstt/sets/tags/" + tag_name;
  std::vector<int32_t> vals;
  if (h5_read_vec(file, dense_path.c_str(), H5T_NATIVE_INT32, vals)) {
    for (size_t i = 0; i < vals.size(); ++i) {
      out[sets_start_id + static_cast<uint64_t>(i)] = vals[i];
    }
  }
  std::string id_path = "tstt/tags/" + tag_name + "/id_list";
  std::string val_path = "tstt/tags/" + tag_name + "/values";
  std::vector<uint64_t> ids;
  vals.clear();
  if (h5_read_vec(file, id_path.c_str(), H5T_NATIVE_UINT64, ids) &&
      h5_read_vec(file, val_path.c_str(), H5T_NATIVE_INT32, vals)) {
    for (size_t i = 0; i < std::min(ids.size(), vals.size()); ++i) {
      out[ids[i]] = vals[i];
    }
  }
}

void expand_set_contents(
    const std::vector<uint64_t>& contents,
    int64_t start_idx, int64_t end_idx, int64_t flags,
    std::vector<uint64_t>& out) {
  out.clear();
  if (end_idx < start_idx || start_idx < 0 || end_idx >= static_cast<int64_t>(contents.size())) return;
  if (flags & MHDF_SET_RANGE_BIT) {
    for (int64_t i = start_idx; i + 1 <= end_idx; i += 2) {
      uint64_t s = contents[static_cast<size_t>(i)];
      uint64_t c = contents[static_cast<size_t>(i + 1)];
      for (uint64_t k = 0; k < c; ++k) out.push_back(s + k);
    }
  } else {
    out.assign(contents.begin() + start_idx, contents.begin() + end_idx + 1);
  }
}

} // namespace

bool load_h5m(const std::string& filename, MeshInput& out, double length_multiplier) {
  hid_t file = H5Fopen(filename.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file < 0) return false;

  // 1. Vertices
  std::vector<double> coords;
  std::vector<hsize_t> cdims;
  int64_t v_start_i64 = 1;
  {
    if (!h5_exists(file, "tstt/nodes/coordinates")) { H5Fclose(file); return false; }
    hid_t ds = H5Dopen2(file, "tstt/nodes/coordinates", H5P_DEFAULT);
    h5_read_attr_i64(ds, "start_id", v_start_i64);
    H5Dclose(ds);
    if (!h5_read_vec(file, "tstt/nodes/coordinates", H5T_NATIVE_DOUBLE, coords, &cdims) || cdims.size() != 2 || cdims[1] != 3) {
      H5Fclose(file);
      return false;
    }
  }
  uint64_t v_start = static_cast<uint64_t>(v_start_i64);
  if (length_multiplier != 1.0) {
    for (double& c : coords) c *= length_multiplier;
  }

  // 2. Triangles (Tri3)
  std::vector<uint64_t> tri_conn;
  std::vector<hsize_t> tdims;
  int64_t t_start_i64 = 0;
  {
    if (!h5_exists(file, "tstt/elements/Tri3/connectivity")) { H5Fclose(file); return false; }
    hid_t ds = H5Dopen2(file, "tstt/elements/Tri3/connectivity", H5P_DEFAULT);
    h5_read_attr_i64(ds, "start_id", t_start_i64);
    H5Dclose(ds);
    if (!h5_read_vec(file, "tstt/elements/Tri3/connectivity", H5T_NATIVE_UINT64, tri_conn, &tdims) || tdims.size() != 2 || tdims[1] != 3) {
      H5Fclose(file);
      return false;
    }
  }
  uint64_t t_start = static_cast<uint64_t>(t_start_i64);
  uint64_t n_all_tris = static_cast<uint64_t>(tdims[0]);
  uint64_t t_end_excl = t_start + n_all_tris;

  // 3. Sets table
  std::vector<int64_t> sets_list;
  std::vector<hsize_t> sdims;
  int64_t s_start_i64 = 0;
  {
    if (!h5_exists(file, "tstt/sets/list")) { H5Fclose(file); return false; }
    hid_t ds = H5Dopen2(file, "tstt/sets/list", H5P_DEFAULT);
    h5_read_attr_i64(ds, "start_id", s_start_i64);
    H5Dclose(ds);
    if (!h5_read_vec(file, "tstt/sets/list", H5T_NATIVE_INT64, sets_list, &sdims) || sdims.size() != 2 || sdims[1] != 4) {
      H5Fclose(file);
      return false;
    }
  }
  uint64_t s_start = static_cast<uint64_t>(s_start_i64);
  size_t n_sets = static_cast<size_t>(sdims[0]);
  std::vector<uint64_t> sets_contents;
  h5_read_vec(file, "tstt/sets/contents", H5T_NATIVE_UINT64, sets_contents);

  auto get_members = [&](uint64_t handle, std::vector<uint64_t>& members) {
    if (handle < s_start) { members.clear(); return; }
    size_t row = static_cast<size_t>(handle - s_start);
    if (row >= n_sets) { members.clear(); return; }
    int64_t c_end = sets_list[row * 4 + 0];
    int64_t c_start = (row == 0) ? 0 : (sets_list[(row - 1) * 4 + 0] + 1);
    int64_t flags = sets_list[row * 4 + 3];
    expand_set_contents(sets_contents, c_start, c_end, flags, members);
  };

  // 4. Tags
  std::unordered_map<uint64_t, int32_t> geom_dim, global_id;
  h5_read_i32_tag_map(file, "GEOM_DIMENSION", s_start, geom_dim);
  h5_read_i32_tag_map(file, "GLOBAL_ID", s_start, global_id);

  std::unordered_map<uint64_t, std::string> category;
  h5_read_opaque_tag_map(file, "CATEGORY", s_start, category);

  std::unordered_map<uint64_t, std::vector<std::string>> name_lists;
  {
    std::unordered_map<uint64_t, std::string> nm;
    h5_read_opaque_tag_map(file, "NAME", s_start, nm);
    for (auto& kv : nm) name_lists[kv.first].push_back(kv.second);
    for (int ei = 0; ei < 16; ++ei) {
      std::string tag = "EXTRA_NAME" + std::to_string(ei);
      if (!h5_exists(file, ("tstt/tags/" + tag + "/id_list").c_str())) break;
      nm.clear();
      h5_read_opaque_tag_map(file, tag, s_start, nm);
      for (auto& kv : nm) name_lists[kv.first].push_back(kv.second);
    }
  }

  // GEOM_SENSE_2: dense (/tstt/sets/tags/GEOM_SENSE_2) and sparse (/tstt/tags/GEOM_SENSE_2/{id_list,values})
  // pairs of uint64 volume handles
  std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> sense2;
  {
    auto read_sense2_ds = [&](const char* val_path, const std::vector<uint64_t>* ids) {
      if (!h5_exists(file, val_path)) return;
      hid_t ds = H5Dopen2(file, val_path, H5P_DEFAULT);
      if (ds < 0) return;
      hid_t sp = H5Dget_space(ds);
      int nd = H5Sget_simple_extent_ndims(sp);
      std::vector<hsize_t> dims(nd > 0 ? nd : 0, 0);
      if (nd > 0) H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
      hid_t tp = H5Dget_type(ds);
      bool is_array = (H5Tget_class(tp) == H5T_ARRAY);
      size_t count = ids ? ids->size() : (nd >= 1 ? static_cast<size_t>(dims[0]) : 0);
      std::vector<uint64_t> vals(count * 2, 0);
      herr_t err = -1;
      if (count == 0) {
        err = 0;
      } else if (is_array) {
        hsize_t arr_dim[1] = {2};
        hid_t mem_t = H5Tarray_create2(H5T_NATIVE_UINT64, 1, arr_dim);
        err = H5Dread(ds, mem_t, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data());
        H5Tclose(mem_t);
      } else if (nd == 2 && dims[1] == 2) {
        err = H5Dread(ds, H5T_NATIVE_UINT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data());
      }
      if (err >= 0) {
        for (size_t i = 0; i < count; ++i) {
          uint64_t fv = vals[2 * i];
          uint64_t bv = vals[2 * i + 1];
          uint64_t h = ids ? (*ids)[i] : (s_start + static_cast<uint64_t>(i));
          if (ids || fv != 0 || bv != 0) {
            sense2[h] = {fv, bv};
          }
        }
      }
      H5Tclose(tp);
      H5Sclose(sp);
      H5Dclose(ds);
    };

    // Dense first, then sparse overrides (matching _read_tag_map)
    read_sense2_ds("tstt/sets/tags/GEOM_SENSE_2", nullptr);
    std::vector<uint64_t> ids;
    if (h5_read_vec(file, "tstt/tags/GEOM_SENSE_2/id_list", H5T_NATIVE_UINT64, ids)) {
      read_sense2_ds("tstt/tags/GEOM_SENSE_2/values", &ids);
    }
  }

  H5Fclose(file);

  // 5. Collect sorted volume & surface handles
  std::vector<uint64_t> vol_handles, surf_handles;
  for (const auto& kv : geom_dim) {
    if (kv.second == 3) vol_handles.push_back(kv.first);
    else if (kv.second == 2) surf_handles.push_back(kv.first);
  }
  std::sort(vol_handles.begin(), vol_handles.end());
  std::sort(surf_handles.begin(), surf_handles.end());

  // 6. Parse DAGMC Groups (materials, graveyard, BCs)
  std::unordered_map<uint64_t, std::string> vol_material;
  std::set<uint64_t> vol_is_graveyard;
  std::unordered_map<uint64_t, BoundaryCondition> surf_bc;
  std::string ic_material = "void";
  std::vector<uint64_t> members;

  for (const auto& kv : category) {
    if (to_lower_str(kv.second) != "group") continue;
    auto nit = name_lists.find(kv.first);
    if (nit == name_lists.end()) continue;
    get_members(kv.first, members);
    for (const auto& gname : nit->second) {
      std::string gl = to_lower_str(trim_str(gname));
      if (gl == "graveyard") {
        for (uint64_t m : members) {
          vol_is_graveyard.insert(m);
          vol_material[m] = "graveyard";
        }
      } else if (gl.rfind("mat:", 0) == 0) {
        std::string mat = trim_str(gname.substr(4));
        size_t slash = mat.find('/');
        if (slash != std::string::npos) mat = trim_str(mat.substr(0, slash));
        std::string mat_low = to_lower_str(mat);
        if (mat_low.size() > 5 && mat_low.compare(mat_low.size() - 5, 5, "_comp") == 0) {
          std::string base = trim_str(mat.substr(0, mat.size() - 5));
          if (!base.empty() && ic_material == "void") ic_material = base;
          continue;
        }
        bool is_gy_mat = (mat_low == "graveyard");
        for (uint64_t m : members) {
          if (is_gy_mat) {
            vol_is_graveyard.insert(m);
            vol_material[m] = "graveyard";
          } else if (vol_material.find(m) == vol_material.end()) {
            vol_material[m] = mat;
          }
        }
      } else if (gl.rfind("boundary:", 0) == 0 || gl.rfind("bc:", 0) == 0) {
        size_t col = gl.find(':');
        std::string bcs = trim_str(gl.substr(col + 1));
        BoundaryCondition bc = BoundaryCondition::TRANSMISSION;
        if (bcs == "vacuum" || bcs == "vac") {
          bc = BoundaryCondition::VACUUM;
        } else if (bcs == "reflective" || bcs == "reflecting" || bcs == "refl") {
          bc = BoundaryCondition::REFLECTIVE;
        } else if (bcs == "transmission" || bcs == "trans") {
          bc = BoundaryCondition::TRANSMISSION;
        } else {
          std::cerr << "AetherMC error: unknown boundary condition '" << gname
                    << "' in '" << filename << "'. Supported: vacuum, reflective, transmission.\n";
          return false;
        }
        for (uint64_t m : members) surf_bc[m] = bc;
      }
    }
  }

  // Detect existing implicit complement
  uint64_t ic_handle = 0;
  for (uint64_t vh : vol_handles) {
    auto nit = name_lists.find(vh);
    if (nit == name_lists.end()) continue;
    for (const auto& nm : nit->second) {
      std::string nl = to_lower_str(nm);
      if (nl.find("implicit") != std::string::npos && nl.find("complement") != std::string::npos) {
        ic_handle = vh;
        break;
      }
    }
    if (ic_handle != 0) break;
  }
  if (ic_handle != 0) {
    vol_handles.erase(std::remove(vol_handles.begin(), vol_handles.end(), ic_handle), vol_handles.end());
    vol_handles.push_back(ic_handle);
  }

  std::unordered_map<uint64_t, int32_t> vol_h_to_idx;
  for (size_t i = 0; i < vol_handles.size(); ++i) {
    vol_h_to_idx[vol_handles[i]] = static_cast<int32_t>(i);
  }

  bool needs_ic = false;
  for (uint64_t sh : surf_handles) {
    auto it = sense2.find(sh);
    uint64_t fv = (it != sense2.end()) ? it->second.first : 0;
    uint64_t bv = (it != sense2.end()) ? it->second.second : 0;
    if (fv == 0 || vol_h_to_idx.find(fv) == vol_h_to_idx.end() ||
        bv == 0 || vol_h_to_idx.find(bv) == vol_h_to_idx.end()) {
      needs_ic = true;
      break;
    }
  }

  out = MeshInput{};
  out.vertices = std::move(coords);

  int32_t ic_idx = -1;
  int32_t max_gid = 0;
  for (size_t i = 0; i < vol_handles.size(); ++i) {
    uint64_t vh = vol_handles[i];
    int32_t gid = global_id.count(vh) ? global_id[vh] : static_cast<int32_t>(i + 1);
    max_gid = std::max(max_gid, gid);
    VolumeMeta vm;
    vm.global_id = gid;
    vm.is_implicit_complement = (vh == ic_handle);
    vm.material = vol_material.count(vh)
        ? vol_material[vh]
        : (vm.is_implicit_complement ? ic_material : "");
    vm.is_graveyard = (vol_is_graveyard.count(vh) > 0);
    if (vm.is_implicit_complement) ic_idx = static_cast<int32_t>(i);
    out.volumes.push_back(std::move(vm));
  }
  if (needs_ic && ic_handle == 0) {
    ic_idx = static_cast<int32_t>(out.volumes.size());
    VolumeMeta icm;
    icm.global_id = max_gid + 1;
    icm.material = ic_material;
    icm.is_implicit_complement = true;
    icm.is_graveyard = false;
    out.volumes.push_back(std::move(icm));
  }

  out.surfaces.reserve(surf_handles.size());
  out.triangles.reserve(n_all_tris * 3);
  out.tri_surf_idx.reserve(n_all_tris);

  for (size_t s_idx = 0; s_idx < surf_handles.size(); ++s_idx) {
    uint64_t sh = surf_handles[s_idx];
    auto sit = sense2.find(sh);
    uint64_t fv_h = (sit != sense2.end()) ? sit->second.first : 0;
    uint64_t bv_h = (sit != sense2.end()) ? sit->second.second : 0;

    int32_t fwd_idx = vol_h_to_idx.count(fv_h) ? vol_h_to_idx[fv_h] : ((fv_h == 0 && ic_idx >= 0) ? ic_idx : -1);
    int32_t bwd_idx = vol_h_to_idx.count(bv_h) ? vol_h_to_idx[bv_h] : ((bv_h == 0 && ic_idx >= 0) ? ic_idx : -1);

    BoundaryCondition bc = surf_bc.count(sh) ? surf_bc[sh] : BoundaryCondition::TRANSMISSION;
    if (vol_is_graveyard.count(fv_h) > 0 || vol_is_graveyard.count(bv_h) > 0) {
      bc = BoundaryCondition::VACUUM;
    }

    SurfaceMeta sm;
    sm.global_id = global_id.count(sh) ? global_id[sh] : static_cast<int32_t>(s_idx + 1);
    sm.fwd_vol_idx = fwd_idx;
    sm.bwd_vol_idx = bwd_idx;
    sm.bc = bc;
    out.surfaces.push_back(sm);

    get_members(sh, members);
    for (uint64_t mh : members) {
      if (mh >= t_start && mh < t_end_excl) {
        size_t tid = static_cast<size_t>(mh - t_start);
        out.triangles.push_back(static_cast<int32_t>(tri_conn[tid * 3 + 0] - v_start));
        out.triangles.push_back(static_cast<int32_t>(tri_conn[tid * 3 + 1] - v_start));
        out.triangles.push_back(static_cast<int32_t>(tri_conn[tid * 3 + 2] - v_start));
        out.tri_surf_idx.push_back(static_cast<int32_t>(s_idx));
      }
    }
  }

  return !out.tri_surf_idx.empty();
}

#else

bool load_h5m(const std::string&, MeshInput&, double) {
  return false; // Built without HDF5 support; use .amc or compile with -DAETHERMC_ENABLE_HDF5=ON
}

#endif

bool load_file(const std::string& filename, MeshInput& out, double length_multiplier) {
  std::string low = to_lower_str(filename);
  if (low.size() >= 4 && low.substr(low.size() - 4) == ".amc") {
    return load_amc(filename, out, length_multiplier);
  }
  if (low.size() >= 4 && low.substr(low.size() - 4) == ".h5m") {
    return load_h5m(filename, out, length_multiplier);
  }
  return false;
}

} // namespace aethermc

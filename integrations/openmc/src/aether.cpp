#include "openmc/aether.h"

#include "openmc/constants.h"
#include "openmc/container_util.h"
#include "openmc/error.h"
#include "openmc/file_utils.h"
#include "openmc/geometry.h"
#include "openmc/geometry_aux.h"
#include "openmc/hdf5_interface.h"
#include "openmc/material.h"
#include "openmc/settings.h"
#include "openmc/string_utils.h"

#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <sstream>
#include <string>

#ifdef OPENMC_AETHERMC_ENABLED

namespace openmc {

//==============================================================================
// AetherUniverse implementation
//==============================================================================

AetherUniverse::AetherUniverse(pugi::xml_node node)
{
  MaterialOverrides material_overrides;
  TemperatureOverrides temperature_overrides;
  DensityOverrides density_overrides;

  if (check_for_node(node, "id")) {
    id_ = std::stoi(get_node_value(node, "id"));
  } else {
    fatal_error("Must specify the id of the AetherMC universe.");
  }

  if (check_for_node(node, "filename")) {
    filename_ = get_node_value(node, "filename");
    std::filesystem::path p(filename_);
    if (p.is_relative()) {
      std::filesystem::path d(dir_name(settings::path_input));
      filename_ = (d / p).string();
    }
  } else {
    fatal_error("Must specify a filename for the AetherMC universe.");
  }

  adjust_geometry_ids_ = false;
  if (check_for_node(node, "auto_geom_ids")) {
    adjust_geometry_ids_ = get_node_value_bool(node, "auto_geom_ids");
  }

  if (check_for_node(node, "length_multiplier")) {
    length_multiplier_ = std::stod(get_node_value(node, "length_multiplier"));
  }

  // Optional nested <cell> overrides (same syntax as <dagmc_universe>)
  if (node.child("cell")) {
    for (pugi::xml_node cell_node : node.children("cell")) {
      if (!check_for_node(cell_node, "id")) {
        fatal_error("Must specify id for each AetherMC cell override in "
                    "<aether_universe>.");
      }

      int32_t cell_id = std::stoi(get_node_value(cell_node, "id"));

      if (check_for_node(cell_node, "region")) {
        fatal_error(fmt::format(
          "AetherMC cell {} override cannot specify a region.", cell_id));
      }
      if (check_for_node(cell_node, "fill")) {
        fatal_error(fmt::format(
          "AetherMC cell {} override currently only supports material fills.",
          cell_id));
      }
      if (check_for_node(cell_node, "universe")) {
        fatal_error(fmt::format(
          "AetherMC cell {} override cannot specify a universe.", cell_id));
      }
      if (check_for_node(cell_node, "translation") ||
          check_for_node(cell_node, "rotation")) {
        fatal_error(fmt::format(
          "AetherMC cell {} override does not support translation or rotation.",
          cell_id));
      }
      if (!check_for_node(cell_node, "material")) {
        fatal_error(fmt::format(
          "AetherMC cell {} override must specify material.", cell_id));
      }

      auto inserted = material_overrides.emplace(
        cell_id, parse_cell_material_xml(cell_node, cell_id));
      if (!inserted.second) {
        fatal_error(fmt::format(
          "Duplicate AetherMC cell override specified for cell {}.", cell_id));
      }

      if (check_for_node(cell_node, "temperature")) {
        temperature_overrides.emplace(
          cell_id, parse_cell_temperature_xml(cell_node, cell_id));
      }

      if (check_for_node(cell_node, "density")) {
        density_overrides.emplace(
          cell_id, parse_cell_density_xml(cell_node, cell_id));
      }
    }
  }

  initialize(material_overrides, temperature_overrides, density_overrides);
}

AetherUniverse::AetherUniverse(
  const std::string& filename, bool auto_geom_ids, double length_multiplier)
  : filename_(filename), adjust_geometry_ids_(auto_geom_ids),
    length_multiplier_(length_multiplier)
{
  set_id();
  initialize();
}

void AetherUniverse::set_id()
{
  int32_t next_univ_id = 0;
  for (const auto& u : model::universes) {
    if (u->id_ > next_univ_id)
      next_univ_id = u->id_;
  }
  id_ = next_univ_id + 1;
}

void AetherUniverse::initialize()
{
  MaterialOverrides material_overrides;
  TemperatureOverrides temperature_overrides;
  initialize(material_overrides, temperature_overrides);
}

void AetherUniverse::initialize(const MaterialOverrides& material_overrides,
  const TemperatureOverrides& temperature_overrides,
  const DensityOverrides& density_overrides)
{
  init_engine();
  init_geometry(material_overrides, temperature_overrides, density_overrides);
}

void AetherUniverse::init_engine()
{
  if (!file_exists(filename_)) {
    fatal_error("Geometry AetherMC file '" + filename_ + "' does not exist!");
  }

  AetherMCConfig cfg = aethermc_default_config();
  AetherMCEngine* raw = aethermc_create(&cfg);
  if (!raw) {
    fatal_error("Failed to allocate AetherMC engine.");
  }

  engine_ = AetherEnginePtr(raw, [](AetherMCEngine* e) {
    if (e)
      aethermc_destroy(e);
  });

  if (!aethermc_load_file(engine_.get(), filename_.c_str(), length_multiplier_)) {
    fatal_error("AetherMC failed to load geometry file '" + filename_ +
                "'. Supported formats: .amc, .h5m (HDF5).");
  }

  AetherMCStats st = aethermc_stats(engine_.get());
  double csdf_pct = (st.csdf_total_voxels > 0)
                      ? (100.0 * st.csdf_interior_voxels / st.csdf_total_voxels)
                      : 0.0;
  write_message(
    fmt::format("AetherMC loaded '{}': {} volumes, {} surfaces, {} tris, "
                "CSDF {}x{}x{} ({:.1f}% interior), {:.2f} MB, built in {:.1f} ms",
      filename_, st.num_volumes, st.num_surfaces, st.num_unique_tris,
      st.csdf_nx, st.csdf_ny, st.csdf_nz, csdf_pct,
      static_cast<double>(st.memory_bytes) / (1024.0 * 1024.0),
      st.build_time_total_ms),
    6);
  if (st.num_non_watertight_volumes > 0) {
    warning(fmt::format(
      "AetherMC geometry '{}' has {} non-watertight volume(s); disabling "
      "collision-distance ray limiting on those cells so escaping rays fail "
      "instead of masking gaps.",
      filename_, st.num_non_watertight_volumes));
  }
}

void AetherUniverse::init_geometry(const MaterialOverrides& material_overrides,
  const TemperatureOverrides& temperature_overrides,
  const DensityOverrides& density_overrides)
{
  int32_t next_cell_id = 0;
  for (const auto& c : model::cells) {
    if (c->id_ > next_cell_id)
      next_cell_id = c->id_;
  }
  cell_idx_offset_ = static_cast<int32_t>(model::cells.size());
  next_cell_id++;

  const int32_t n_vols = aethermc_num_volumes(engine_.get());
  has_graveyard_ = false;

  for (int32_t i = 0; i < n_vols; ++i) {
    auto c = std::make_unique<AetherCell>(engine_, i);
    int32_t gid = aethermc_volume_global_id(engine_.get(), i);
    c->id_ = adjust_geometry_ids_ ? next_cell_id++ : (gid > 0 ? gid : next_cell_id++);
    c->universe_ = this->id_;
    c->fill_ = C_NONE;

    bool is_ic = aethermc_volume_is_implicit_complement(engine_.get(), i) != 0;
    bool is_gy = aethermc_volume_is_graveyard(engine_.get(), i) != 0;
    if (is_ic) {
      c->name_ = "implicit complement";
    }
    if (is_gy) {
      has_graveyard_ = true;
    }

    auto in_map = model::cell_map.find(c->id_);
    if (in_map == model::cell_map.end()) {
      model::cell_map[c->id_] = static_cast<int32_t>(model::cells.size());
    } else {
      fatal_error(fmt::format(
        "AetherMC Universe {} contains a cell with ID {}, which already exists "
        "elsewhere in the geometry. Setting auto_geom_ids=True may resolve "
        "this issue.",
        this->id_, c->id_));
    }

    // Material assignment
    const char* raw_mat = aethermc_volume_material(engine_.get(), i);
    std::string mat_str = raw_mat ? std::string(raw_mat) : std::string();
    to_lower(mat_str);

    if (mat_str == "graveyard") {
      has_graveyard_ = true;
    }

    if (material_overrides.count(c->id_)) {
      override_assign_material(c, material_overrides);
    } else if (mat_str.empty() && !is_ic && !is_gy) {
      fatal_error(fmt::format(
        "AetherMC cell {} (volume global ID {}) has no material assigned in '{}'. "
        "Assign a mat:<name> group (or mat:void for explicit void) or provide a "
        "<cell> material override in geometry.xml.",
        c->id_, gid, filename_));
    } else if (mat_str.empty() || mat_str == "void" || mat_str == "vacuum" ||
               mat_str == "graveyard" || is_gy) {
      c->material_.push_back(MATERIAL_VOID);
    } else {
      assign_material(mat_str, c);
    }

    // Temperature overrides
    if (temperature_overrides.count(c->id_)) {
      if (c->material_.empty() || c->material_[0] == MATERIAL_VOID) {
        fatal_error(fmt::format("AetherMC cell {} was specified with a "
                                "temperature but no non-void material.",
          c->id_));
      }
      c->sqrtkT_.clear();
      const auto& temps = temperature_overrides.at(c->id_);
      c->sqrtkT_.reserve(temps.size());
      for (double T : temps) {
        c->sqrtkT_.push_back(std::sqrt(K_BOLTZMANN * T));
      }
    }

    // Density overrides
    if (density_overrides.count(c->id_)) {
      if (c->material_.empty() || c->material_[0] == MATERIAL_VOID) {
        fatal_error(fmt::format("AetherMC cell {} was specified with a density "
                                "but no non-void material.",
          c->id_));
      }
      c->density_mult_ = density_overrides.at(c->id_);
    }

    // Default temperature for non-void cells
    if (c->material_[0] != MATERIAL_VOID && c->sqrtkT_.empty()) {
      const auto& mat =
        model::materials[model::material_map.at(c->material_[0])];
      if (mat->temperature() > 0.0) {
        c->sqrtkT_.push_back(std::sqrt(K_BOLTZMANN * mat->temperature()));
      } else {
        c->sqrtkT_.push_back(
          std::sqrt(K_BOLTZMANN * settings::temperature_default));
      }
    }

    model::cells.emplace_back(std::move(c));
  }

  if (settings::check_overlaps) {
    model::overlap_check_count.resize(model::cells.size(), 0);
  }

  // Register surfaces
  int32_t next_surf_id = 0;
  for (const auto& s : model::surfaces) {
    if (s->id_ > next_surf_id)
      next_surf_id = s->id_;
  }
  surf_idx_offset_ = static_cast<int32_t>(model::surfaces.size());
  next_surf_id++;

  const int32_t n_surfs = aethermc_num_surfaces(engine_.get());
  for (int32_t i = 0; i < n_surfs; ++i) {
    auto s = std::make_unique<AetherSurface>(engine_, i);
    int32_t gid = aethermc_surface_global_id(engine_.get(), i);
    s->id_ = adjust_geometry_ids_ ? next_surf_id++ : (gid > 0 ? gid : next_surf_id++);

    if (contains(settings::source_write_surf_id, s->id_) ||
        settings::source_write_surf_id.empty()) {
      s->surf_source_ = true;
    }

    uint8_t bc = aethermc_surface_bc(engine_.get(), i);
    if (bc == 1) {
      s->bc_ = make_unique<VacuumBC>();
    } else if (bc == 2) {
      s->bc_ = make_unique<ReflectiveBC>();
    }

    auto in_map = model::surface_map.find(s->id_);
    if (in_map == model::surface_map.end()) {
      model::surface_map[s->id_] = static_cast<int32_t>(model::surfaces.size());
    } else {
      fatal_error(fmt::format("Surface ID {} exists in both AetherMC Universe "
                              "{} and another geometry.",
        s->id_, this->id_));
    }

    model::surfaces.emplace_back(std::move(s));
  }
}

void AetherUniverse::assign_material(
  std::string mat_string, std::unique_ptr<AetherCell>& c) const
{
  bool mat_found_by_name = false;
  to_lower(mat_string);
  for (const auto& m : model::materials) {
    std::string m_name = m->name();
    to_lower(m_name);
    if (mat_string == m_name) {
      if (!mat_found_by_name) {
        mat_found_by_name = true;
        c->material_.push_back(m->id_);
      } else {
        fatal_error(fmt::format(
          "More than one material found with name '{}'. Please ensure "
          "materials have unique names when assigning AetherMC materials.",
          mat_string));
      }
    }
  }

  if (!mat_found_by_name) {
    bool found_by_id = true;
    try {
      int32_t id = std::stoi(mat_string);
      if (model::material_map.find(id) == model::material_map.end()) {
        found_by_id = false;
      } else {
        c->material_.emplace_back(id);
      }
    } catch (const std::invalid_argument&) {
      found_by_id = false;
    }

    if (!found_by_id) {
      fatal_error(
        fmt::format("Material with name/ID '{}' not found for AetherMC cell {}",
          mat_string, c->id_));
    }
  }
}

void AetherUniverse::override_assign_material(std::unique_ptr<AetherCell>& c,
  const MaterialOverrides& material_overrides) const
{
  const auto& mat_overrides = material_overrides.at(c->id_);
  for (auto mat_id : mat_overrides) {
    if (mat_id != MATERIAL_VOID &&
        model::material_map.find(mat_id) == model::material_map.end()) {
      fatal_error(fmt::format(
        "Material with ID '{}' not found for AetherMC cell {}", mat_id, c->id_));
    }
    c->material_.push_back(mat_id);
  }
}

int32_t AetherUniverse::implicit_complement_idx() const
{
  int32_t ic = aethermc_implicit_complement_idx(engine_.get());
  return (ic >= 0) ? (cell_idx_offset_ + ic) : C_NONE;
}

bool AetherUniverse::find_cell(GeometryState& p) const
{
  Position r = p.r_local();
  Direction u = p.u_local();
  double pnt[3] = {r.x, r.y, r.z};
  double dir[3] = {u.x, u.y, u.z};

  int32_t vol = aethermc_find_volume(engine_.get(), pnt, dir);
  if (vol >= 0) {
    p.lowest_coord().cell() = cell_idx_offset_ + vol;
    return true;
  }

  // If not found and this is a nested universe, place in implicit complement
  if (model::universe_map[this->id_] != model::root_universe) {
    int32_t ic_idx = implicit_complement_idx();
    if (ic_idx != C_NONE) {
      p.lowest_coord().cell() = ic_idx;
      return true;
    }
  }
  return false;
}

void AetherUniverse::to_hdf5(hid_t universes_group) const
{
  auto group = create_group(universes_group, fmt::format("universe {}", id_));
  write_string(group, "geom_type", "aether", false);
  write_string(group, "filename", filename_, false);
  write_attribute(
    group, "auto_geom_ids", static_cast<int>(adjust_geometry_ids_));
  write_attribute(group, "length_multiplier", length_multiplier_);
  close_group(group);
}

//==============================================================================
// AetherCell implementation
//==============================================================================

AetherCell::AetherCell(AetherEnginePtr engine, int32_t vol_idx)
  : Cell {}, engine_(std::move(engine)), vol_idx_(vol_idx),
    is_watertight_(aethermc_volume_is_watertight(engine_.get(), vol_idx) != 0)
{}

std::pair<double, int32_t> AetherCell::distance(
  Position r, Direction u, int32_t on_surface, GeometryState* p) const
{
  const auto& univ = model::universes[p ? p->lowest_coord().universe()
                                        : model::universe_map[universe_]];
  auto* aether_univ = static_cast<AetherUniverse*>(univ.get());
  if (!aether_univ) {
    fatal_error("AetherMC call made for particle in a non-AetherMC universe.");
  }

  int32_t excl_tri =
    (p && on_surface != SURFACE_NONE) ? p->aether_last_tri() : -1;
  double max_dist = (p && is_watertight_) ? p->aether_max_dist() : INFTY;

  double pnt[3] = {r.x, r.y, r.z};
  double dir[3] = {u.x, u.y, u.z};
  AetherMCRayHit hit = aethermc_ray_fire(
    engine_.get(), vol_idx_, pnt, dir, max_dist, excl_tri, 1);

  if (hit.surf_idx >= 0) {
    int32_t surf_token = aether_univ->surface_token(hit.surf_idx);
    if (p) {
      p->aether_last_tri() = hit.tri_id;
      p->aether_next_cell() = (hit.next_vol_idx >= 0)
                                ? aether_univ->cell_index(hit.next_vol_idx)
                                : -1;
    }
    return {hit.dist, surf_token};
  }

  if (p) {
    p->aether_last_tri() = -1;
    p->aether_next_cell() = -1;
  }

  // Bounded ray (collision or time cutoff happens strictly before any surface)
  if (hit.short_circuited || max_dist < INFTY) {
    return {INFTY, -1};
  }

  bool is_ic = aethermc_volume_is_implicit_complement(engine_.get(), vol_idx_) != 0;
  if (!is_ic || is_root_universe(aether_univ->id_)) {
    if (settings::run_mode == RunMode::PLOTTING || !p ||
        p->lowest_coord().cell() == C_NONE) {
      return {INFTY, -1};
    }
    std::string material_id =
      p->material() == MATERIAL_VOID
        ? "-1 (VOID)"
        : std::to_string(model::materials[p->material()]->id());
    p->mark_as_lost(fmt::format(
      "No intersection found with AetherMC cell {}, filled with material {}",
      id_, material_id));
  }

  return {INFTY, -1};
}

bool AetherCell::contains(Position r, Direction u, int32_t on_surface) const
{
  double pnt[3] = {r.x, r.y, r.z};
  double dir[3] = {u.x, u.y, u.z};
  return aethermc_point_in_volume(engine_.get(), vol_idx_, pnt, dir) != 0;
}

BoundingBox AetherCell::bounding_box() const
{
  double lo[3], hi[3];
  aethermc_volume_bbox(engine_.get(), vol_idx_, lo, hi);
  return {{lo[0], lo[1], lo[2]}, {hi[0], hi[1], hi[2]}};
}

void AetherCell::to_hdf5_inner(hid_t group_id) const
{
  write_string(group_id, "geom_type", "aether", false);
}

//==============================================================================
// AetherSurface implementation
//==============================================================================

AetherSurface::AetherSurface(AetherEnginePtr engine, int32_t surf_idx)
  : Surface {}, engine_(std::move(engine)), surf_idx_(surf_idx)
{}

double AetherSurface::evaluate(Position r) const
{
  return 0.0;
}

double AetherSurface::distance(Position r, Direction u, bool coincident) const
{
  double pnt[3] = {r.x, r.y, r.z};
  double dir[3] = {u.x, u.y, u.z};
  double d = aethermc_ray_fire_surface(engine_.get(), surf_idx_, pnt, dir);
  return (d >= 0.0) ? d : INFTY;
}

Direction AetherSurface::normal(Position r) const
{
  double pnt[3] = {r.x, r.y, r.z};
  double nrm[3] = {0.0, 0.0, 1.0};
  aethermc_get_normal(engine_.get(), surf_idx_, pnt, nrm, -1);
  return {nrm[0], nrm[1], nrm[2]};
}

Direction AetherSurface::reflect(
  Position r, Direction u, GeometryState* p) const
{
  double pnt[3] = {r.x, r.y, r.z};
  double nrm[3] = {0.0, 0.0, 1.0};
  int32_t last_tri = p ? p->aether_last_tri() : -1;
  aethermc_get_normal(engine_.get(), surf_idx_, pnt, nrm, last_tri);
  return u.reflect({nrm[0], nrm[1], nrm[2]});
}

//==============================================================================
// Non-member functions
//==============================================================================

void read_aether_universes(pugi::xml_node node)
{
  for (pugi::xml_node aether_node : node.children("aether_universe")) {
    model::universes.push_back(std::make_unique<AetherUniverse>(aether_node));
    model::universe_map[model::universes.back()->id_] =
      static_cast<int32_t>(model::universes.size()) - 1;
  }
}

void check_aether_root_univ()
{
  const auto& ru = model::universes[model::root_universe];
  if (ru->geom_type() == GeometryType::AETHER) {
    auto* aether_univ = dynamic_cast<AetherUniverse*>(ru.get());
    if (aether_univ && !aether_univ->has_graveyard()) {
      warning(
        "No graveyard volume found in the AetherMC model. "
        "Ensure vacuum boundary conditions exist on the outer boundary.");
    }
  }
}

int32_t aether_next_cell(
  int32_t surf, int32_t curr_cell, int32_t univ, Position r, Direction u)
{
  auto* surfp = dynamic_cast<AetherSurface*>(model::surfaces[surf].get());
  auto* cellp = dynamic_cast<AetherCell*>(model::cells[curr_cell].get());
  auto* univp = static_cast<AetherUniverse*>(model::universes[univ].get());
  if (!surfp || !cellp || !univp)
    return -1;

  double hit_pt[3] = {r.x, r.y, r.z};
  double dir[3] = {u.x, u.y, u.z};
  int32_t next_vol = aethermc_resolve_next_volume(
    univp->engine(), surfp->surf_idx(), cellp->vol_idx(), hit_pt, dir);
  if (next_vol < 0)
    return -1;
  return univp->cell_index(next_vol);
}

} // namespace openmc

#else

namespace openmc {

void read_aether_universes(pugi::xml_node node)
{
  if (check_for_node(node, "aether_universe")) {
    fatal_error("AetherMC Universes are present but OpenMC was not configured "
                "with AetherMC (-DOPENMC_USE_AETHERMC=ON).");
  }
}

void check_aether_root_univ() {}

} // namespace openmc

#endif // OPENMC_AETHERMC_ENABLED

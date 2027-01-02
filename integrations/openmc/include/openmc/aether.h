#ifndef OPENMC_AETHER_H
#define OPENMC_AETHER_H

#include "openmc/xml_interface.h"

namespace openmc {

void read_aether_universes(pugi::xml_node node);
void check_aether_root_univ();

} // namespace openmc

#ifdef OPENMC_AETHERMC_ENABLED

#include "aethermc/aethermc_c.h"

#include "openmc/cell.h"
#include "openmc/particle.h"
#include "openmc/position.h"
#include "openmc/surface.h"
#include "openmc/universe.h"
#include "openmc/vector.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>

namespace openmc {

using AetherEnginePtr = std::shared_ptr<AetherMCEngine>;

class AetherSurface : public Surface {
public:
  AetherSurface(AetherEnginePtr engine, int32_t surf_idx);

  double evaluate(Position r) const override;
  double distance(Position r, Direction u, bool coincident) const override;
  Direction normal(Position r) const override;
  Direction reflect(
    Position r, Direction u, GeometryState* p = nullptr) const override;

  inline void to_hdf5_inner(hid_t group_id) const override {}

  GeometryType geom_type() const override { return GeometryType::AETHER; }

  const AetherMCEngine* engine() const { return engine_.get(); }
  int32_t surf_idx() const { return surf_idx_; }

private:
  AetherEnginePtr engine_;
  int32_t surf_idx_;
};

class AetherCell : public Cell {
public:
  AetherCell(AetherEnginePtr engine, int32_t vol_idx);

  bool contains(Position r, Direction u, int32_t on_surface) const override;

  std::pair<double, int32_t> distance(Position r, Direction u,
    int32_t on_surface, GeometryState* p) const override;

  BoundingBox bounding_box() const override;

  void to_hdf5_inner(hid_t group_id) const override;

  GeometryType geom_type() const override { return GeometryType::AETHER; }

  const AetherMCEngine* engine() const { return engine_.get(); }
  int32_t vol_idx() const { return vol_idx_; }

private:
  AetherEnginePtr engine_;
  int32_t vol_idx_;
  bool is_watertight_ {true};
};

class AetherUniverse : public Universe {
public:
  using MaterialOverrides = std::unordered_map<int32_t, vector<int32_t>>;
  using TemperatureOverrides = std::unordered_map<int32_t, vector<double>>;
  using DensityOverrides = std::unordered_map<int32_t, vector<double>>;

  explicit AetherUniverse(pugi::xml_node node);

  explicit AetherUniverse(const std::string& filename,
    bool auto_geom_ids = false, double length_multiplier = 1.0);

  void initialize();
  void initialize(const MaterialOverrides& material_overrides,
    const TemperatureOverrides& temperature_overrides,
    const DensityOverrides& density_overrides = {});

  bool find_cell(GeometryState& p) const override;
  void to_hdf5(hid_t universes_group) const override;
  GeometryType geom_type() const override { return GeometryType::AETHER; }

  // Index mapping helpers between 0-based AetherMC indices and OpenMC arrays
  int32_t cell_index(int32_t vol_idx) const { return cell_idx_offset_ + vol_idx; }
  int32_t surface_index(int32_t surf_idx) const { return surf_idx_offset_ + surf_idx; }
  int32_t surface_token(int32_t surf_idx) const { return surf_idx_offset_ + surf_idx + 1; }
  int32_t implicit_complement_idx() const;

  const AetherMCEngine* engine() const { return engine_.get(); }
  const std::string& filename() const { return filename_; }
  bool has_graveyard() const { return has_graveyard_; }
  double length_multiplier() const { return length_multiplier_; }

  int32_t cell_idx_offset_ {0};
  int32_t surf_idx_offset_ {0};

private:
  void set_id();
  void init_engine();
  void init_geometry(const MaterialOverrides& material_overrides,
    const TemperatureOverrides& temperature_overrides,
    const DensityOverrides& density_overrides);
  void assign_material(
    std::string mat_string, std::unique_ptr<AetherCell>& c) const;
  void override_assign_material(std::unique_ptr<AetherCell>& c,
    const MaterialOverrides& material_overrides) const;

  AetherEnginePtr engine_;
  std::string filename_;
  bool adjust_geometry_ids_ {false};
  bool has_graveyard_ {false};
  double length_multiplier_ {1.0};
};

// Fallback next-cell lookup for non-conformal or uncached crossings
int32_t aether_next_cell(
  int32_t surf, int32_t curr_cell, int32_t univ, Position r, Direction u);

} // namespace openmc

#endif // OPENMC_AETHERMC_ENABLED

#endif // OPENMC_AETHER_H

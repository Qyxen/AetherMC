#ifndef OPENMC_AETHER_MESH_H
#define OPENMC_AETHER_MESH_H

#ifdef OPENMC_AETHERMC_ENABLED

#include <string>
#include <utility>
#include <vector>

#include "aethermc/tetmesh_c.h"
#include "openmc/mesh.h"

namespace openmc {

class AetherMesh : public UnstructuredMesh {
public:
  AetherMesh() = default;
  explicit AetherMesh(pugi::xml_node node);
  explicit AetherMesh(hid_t group);
  AetherMesh(const std::string& filename, double length_multiplier = 1.0,
    const std::string& options = {});
  ~AetherMesh() override;

  AetherMesh(const AetherMesh&) = delete;
  AetherMesh& operator=(const AetherMesh&) = delete;

  static const std::string mesh_lib_type;

  void prepare_for_point_location() override;

  Position sample_element(int32_t bin, uint64_t* seed) const override;

  void bins_crossed(Position r0, Position r1, const Direction& u,
    vector<int>& bins, vector<double>& lengths) const override;

  int get_bin(Position r) const override;

  int n_bins() const override;

  int n_surface_bins() const override;

  std::pair<vector<double>, vector<double>> plot(
    Position plot_ll, Position plot_ur) const override;

  std::string library() const override;

  void add_score(const std::string& score) override;

  void remove_scores() override;

  void set_score_data(const std::string& score, const vector<double>& values,
    const vector<double>& std_dev) override;

  void write(const std::string& base_filename) const override;

  Position centroid(int bin) const override;

  int n_vertices() const override;

  Position vertex(int id) const override;

  std::vector<int> connectivity(int id) const override;

  double volume(int bin) const override;

private:
  void initialize() override;

  AetherMCTetMesh* mesh_ {nullptr};
  std::vector<std::pair<std::string, std::vector<double>>> score_fields_;
};

} // namespace openmc

#endif // OPENMC_AETHERMC_ENABLED

#endif // OPENMC_AETHER_MESH_H

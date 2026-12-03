/** @file ResultsJSON.H
 *  @brief Structured JSON output for transport results (BPX/BattINFO compatible).
 */
// --- ResultsJSON.H ---
//
// Structured JSON output for OpenImpala transport property results.
//
// Implements the "Mimic and Passthrough" strategy for interoperability
// with battery modelling standards (BPX, BattINFO, BDF):
//
//   - "openimpala" block: native results with full solver provenance
//   - "units" block: SI unit annotations (BattINFO-aligned)
//   - "bpx" block: BPX-compatible electrode fragment for PyBaMM import
//   - "provenance" block: passthrough metadata (sample_id, provenance_uri)
//     for linking to external digital-twin databases (Faraday Engine, BDF)
//
// The JSON output is written alongside the existing results.txt file.
//
// Usage:
//   OpenImpala::ResultsJSON json;
//   json.setPhysicsConfig(physics_config);
//   json.setGridInfo(nx, ny, nz, box_size);
//   json.setSolverInfo("FlexGMRES", converged);
//   json.setProvenance(sample_id, provenance_uri);
//   json.setVolumeFraction(vf);
//   json.addDirectionResult("X", D_eff_ratio);
//   json.setBPXElectrode("negative");            // optional: enable BPX fragment
//   json.write("/path/to/results.json");

#ifndef RESULTSJSON_H
#define RESULTSJSON_H

#include "PhysicsConfig.H"

#ifndef OPENIMPALA_UNIT_TEST
#include <AMReX_SPACE.H>
#else
#ifndef AMREX_SPACEDIM
#define AMREX_SPACEDIM 3
#endif
#ifndef AMREX_D_DECL
#define AMREX_D_DECL(a, b, c) a, b, c
#endif
#endif

#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace OpenImpala {

class ResultsJSON {
public:
    // --- Setters for each data category ---

    void setPhysicsConfig(const PhysicsConfig& cfg) {
        m_physics = cfg;
    }

    void setInputFile(const std::string& filename) {
        m_input_file = filename;
    }

    void setPhaseId(int phase_id) {
        m_phase_id = phase_id;
    }

    void setGridInfo(int nx, int ny, int nz, int box_size) {
        m_nx = nx;
        m_ny = ny;
        m_nz = nz;
        m_box_size = box_size;
    }

    void setSolverInfo(const std::string& solver, bool converged) {
        m_solver = solver;
        m_converged = converged;
    }

    void setProvenance(const std::string& sample_id, const std::string& provenance_uri) {
        m_sample_id = sample_id;
        m_provenance_uri = provenance_uri;
    }

    void setVolumeFraction(Real vf) {
        m_volume_fraction = vf;
    }

    void addDirectionResult(const std::string& dir, Real D_eff_ratio) {
        m_deff_ratios[dir] = D_eff_ratio;
    }

    /// Set BPX electrode type to enable BPX-compatible output fragment.
    /// Valid values: "negative", "positive", "separator".
    void setBPXElectrode(const std::string& electrode) {
        m_bpx_electrode = electrode;
    }

    // --- Microstructure parameter setters ---

    /// Set corrected specific surface area (Cauchy-Crofton corrected, voxel units).
    void setSpecificSurfaceArea(Real ssa) {
        m_ssa = ssa;
        m_has_ssa = true;
    }

    /// Set raw specific surface area (uncorrected voxel face count per volume).
    void setSpecificSurfaceAreaRaw(Real ssa_raw) {
        m_ssa_raw = ssa_raw;
        m_has_ssa_raw = true;
    }

    /// Set electrochemically active (percolating) specific surface area.
    void setActiveSpecificSurfaceArea(Real ssa_active, Real ssa_active_raw,
                                      const std::string& direction) {
        m_ssa_active = ssa_active;
        m_ssa_active_raw = ssa_active_raw;
        m_ssa_active_dir = direction;
        m_has_ssa_active = true;
    }

    /// Summary payload for rigorous greyscale transport bounds [J^-, J^+] in a flow direction.
    struct CertifiedBoundsJSONData {
        bool feasible = true;
        Real feasibility_violation = 0.0;
        Real j_lower = 0.0;
        Real j_upper = 1.0;
        Real primal_lower = 0.0;
        Real primal_upper = 1.0;
        Real phi_min = 0.0;
        Real phi_max = 1.0;
        Real tau_lower = 1.0;
        bool tau_upper_finite = false;
        Real tau_upper = 0.0;
        Real dual_gap_rel_lower = 0.0;
        Real dual_gap_rel_upper = 0.0;
        Real solver_slack_lower = 0.0;
        Real solver_slack_upper = 0.0;
        Real eps = 0.0;
        Real sigma_ratio = 0.0;
        int refinement = 1;
        Real psf_sigma_fine = 0.0;
        int fine_nx = 0;
        int fine_ny = 0;
        int fine_nz = 0;
        int coarse_nx = 0;
        int coarse_ny = 0;
        int coarse_nz = 0;
        int fista_iters_lower = 0;
        int fista_iters_upper = 0;
    };

    /// Attach certified greyscale bounds [J^-, J^+] for a flow direction ("X", "Y", "Z").
    void setDirectionCertifiedBounds(const std::string& dir, const CertifiedBoundsJSONData& cb) {
        m_certified_bounds[dir] = cb;
    }

    /// Summary payload for blocking-electrode / reaction-source tortuosity in a flow direction.
    struct ElectrodeTortuosityJSONData {
        std::string inlet = "lo";
        std::string source_mode = "pore_volume";
        Real tortuosity = 0.0;
        Real deff_ratio = 0.0;
        Real open_volume_fraction = 0.0;
        Real through_volume_fraction = 0.0;
        Real dead_end_volume_fraction = 0.0;
        bool converged = false;
        int iterations = 0;
        Real residual_norm = 0.0;
    };

    /// Attach blocking-electrode tortuosity summary for a flow direction ("X", "Y", "Z").
    void setDirectionElectrodeTortuosity(const std::string& dir,
                                         const ElectrodeTortuosityJSONData& et) {
        m_electrode_tortuosity[dir] = et;
    }

    /// Set summary statistics of the local 3-D diffusive flux magnitude for a direction.
    void setDirectionFluxStats(const std::string& dir, Real mean_mag, Real max_mag, Real std_mag,
                               const std::vector<Real>& hist_edges = {},
                               const std::vector<long long>& hist_counts = {}) {
        DirectionFluxStats fs;
        fs.mean_magnitude = mean_mag;
        fs.max_magnitude = max_mag;
        fs.std_magnitude = std_mag;
        fs.histogram_edges = hist_edges;
        fs.histogram_counts = hist_counts;
        m_flux_stats[dir] = std::move(fs);
    }

    /// Set multi-phase volume fractions (phase_id -> VF).
    void setMultiPhaseVolumeFractions(const std::map<int, Real>& phase_vfs) {
        m_phase_vfs = phase_vfs;
    }

    /// Set macro-geometric parameters (thickness, cross-section, volume).
    void setMacroGeometry(Real thickness, Real cross_section, Real total_volume) {
        m_macro_thickness = thickness;
        m_macro_cross_section = cross_section;
        m_macro_volume = total_volume;
        m_has_macro = true;
    }

    /// Set through-thickness volume fraction profile for a direction.
    void setThroughThicknessProfile(const std::string& dir, const std::vector<Real>& vf_profile) {
        m_tt_profiles[dir] = vf_profile;
    }

    /// Set solid-phase Bruggeman exponent.
    void setSolidPhaseBruggeman(Real b_s) {
        m_solid_bruggeman = b_s;
        m_has_solid_bruggeman = true;
    }

    /// Set particle size distribution results.
    void setParticleSizeDistribution(Real mean_radius, int num_particles,
                                     const std::vector<Real>& radii) {
        m_psd_mean_radius = mean_radius;
        m_psd_num_particles = num_particles;
        m_psd_radii = radii;
        m_has_psd = true;
    }

    /// Set the full effective diffusivity tensor (from homogenization).
    void setDeffTensor(const Real tensor[AMREX_SPACEDIM][AMREX_SPACEDIM]) {
        for (int r = 0; r < AMREX_SPACEDIM; ++r) {
            for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                m_deff_tensor[r][c] = tensor[r][c];
            }
        }
        m_has_deff_tensor = true;
    }

    /// Set voxel size in meters for unit conversion in BPX output.
    void setVoxelSize(Real voxel_size_m) {
        m_voxel_size_m = voxel_size_m;
    }

    // --- Build the JSON object ---
    nlohmann::ordered_json buildJSON() const {
        nlohmann::ordered_json j;

        // --- openimpala block: native results with full provenance ---
        auto& oi = j["openimpala"];
        oi["version"] = OPENIMPALA_VERSION;
        oi["physics_type"] = m_physics.name;
        oi["input_file"] = m_input_file;
        oi["phase_id"] = m_phase_id;

        if (m_physics.bulk_property != 1.0) {
            oi["bulk_property"] = m_physics.bulk_property;
            oi["bulk_property_label"] = m_physics.coeff_label + "_bulk";
        }

        oi["solver"] = m_solver;
        oi["converged"] = m_converged;

        auto& grid = oi["grid"];
        grid["nx"] = m_nx;
        grid["ny"] = m_ny;
        grid["nz"] = m_nz;
        grid["box_size"] = m_box_size;

        oi["volume_fraction"] = m_volume_fraction;

        // Per-direction results
        auto& results = oi["results"];
        for (const auto& [dir, ratio] : m_deff_ratios) {
            auto& dir_obj = results[dir];
            const Real tau_pt = m_physics.tortuosityFactor(ratio, m_volume_fraction);
            dir_obj[m_physics.ratio_label] = ratio;
            dir_obj["tortuosity"] = tau_pt;

            if (m_physics.bulk_property != 1.0) {
                dir_obj[m_physics.eff_property_label] = m_physics.effectiveProperty(ratio);
            }
            if (m_physics.type == PhysicsType::ElectricalConductivity) {
                dir_obj["formation_factor"] = m_physics.formationFactor(ratio);
            }
            if (m_certified_bounds.find(dir) != m_certified_bounds.end()) {
                auto& seg_obj = dir_obj["segmented_point_estimate"];
                seg_obj[m_physics.ratio_label] = ratio;
                seg_obj["tortuosity"] = tau_pt;
                seg_obj["volume_fraction"] = m_volume_fraction;
            }
            auto fs_it = m_flux_stats.find(dir);
            if (fs_it != m_flux_stats.end()) {
                auto& fobj = dir_obj["flux_stats"];
                fobj["mean_magnitude"] = fs_it->second.mean_magnitude;
                fobj["max_magnitude"] = fs_it->second.max_magnitude;
                fobj["std_magnitude"] = fs_it->second.std_magnitude;
                if (!fs_it->second.histogram_edges.empty()) {
                    fobj["histogram_edges"] = fs_it->second.histogram_edges;
                    fobj["histogram_counts"] = fs_it->second.histogram_counts;
                }
            }
        }

        for (const auto& [dir, cb] : m_certified_bounds) {
            auto& cobj = results[dir]["certified_bounds"];
            cobj["feasible"] = cb.feasible;
            cobj["feasibility_violation"] = cb.feasibility_violation;
            if (cb.feasible && std::isfinite(cb.j_lower) && std::isfinite(cb.j_upper)) {
                cobj["J_lower"] = cb.j_lower;
                cobj["J_upper"] = cb.j_upper;
                cobj["primal_lower"] = cb.primal_lower;
                cobj["primal_upper"] = cb.primal_upper;
                cobj["phi_bounds"] = {cb.phi_min, cb.phi_max};
                if (cb.tau_upper_finite && std::isfinite(cb.tau_upper)) {
                    cobj["tortuosity_interval"] = {cb.tau_lower, cb.tau_upper};
                } else {
                    const nlohmann::ordered_json tau_lo_j =
                        std::isfinite(cb.tau_lower) ? nlohmann::ordered_json(cb.tau_lower)
                                                    : nlohmann::ordered_json(nullptr);
                    cobj["tortuosity_interval"] =
                        nlohmann::ordered_json::array({tau_lo_j, nullptr});
                }
            } else {
                cobj["J_lower"] = nullptr;
                cobj["J_upper"] = nullptr;
                cobj["primal_lower"] = nullptr;
                cobj["primal_upper"] = nullptr;
                cobj["phi_bounds"] = nlohmann::ordered_json::array({nullptr, nullptr});
                cobj["tortuosity_interval"] = nlohmann::ordered_json::array({nullptr, nullptr});
            }
            cobj["dual_gap_rel"] = {{"lower", cb.dual_gap_rel_lower},
                                    {"upper", cb.dual_gap_rel_upper}};
            cobj["inexact_solver_slack"] = {{"lower", cb.solver_slack_lower},
                                            {"upper", cb.solver_slack_upper}};
            cobj["eps"] = cb.eps;
            cobj["sigma_ratio"] = cb.sigma_ratio;
            cobj["refinement"] = cb.refinement;
            cobj["psf_sigma_fine"] = cb.psf_sigma_fine;
            cobj["fine_grid"] = {cb.fine_nx, cb.fine_ny, cb.fine_nz};
            cobj["coarse_grid"] = {cb.coarse_nx, cb.coarse_ny, cb.coarse_nz};
            cobj["fista_iters"] = {{"lower", cb.fista_iters_lower},
                                   {"upper", cb.fista_iters_upper}};
            if (m_physics.bulk_property != 1.0) {
                if (cb.feasible && std::isfinite(cb.j_lower) && std::isfinite(cb.j_upper)) {
                    cobj[m_physics.eff_property_label + "_interval"] = {
                        m_physics.effectiveProperty(cb.j_lower),
                        m_physics.effectiveProperty(cb.j_upper)};
                } else {
                    cobj[m_physics.eff_property_label + "_interval"] =
                        nlohmann::ordered_json::array({nullptr, nullptr});
                }
            }
        }

        for (const auto& [dir, et] : m_electrode_tortuosity) {
            auto& eobj = results[dir]["electrode_tortuosity"];
            eobj["inlet"] = et.inlet;
            eobj["source_mode"] = et.source_mode;
            eobj[m_physics.ratio_label] = std::isfinite(et.deff_ratio) ? et.deff_ratio : Real(0.0);
            if (std::isfinite(et.tortuosity)) {
                eobj["tortuosity"] = et.tortuosity;
            } else {
                eobj["tortuosity"] = nullptr;
            }
            eobj["open_volume_fraction"] = et.open_volume_fraction;
            eobj["through_volume_fraction"] = et.through_volume_fraction;
            eobj["dead_end_volume_fraction"] = et.dead_end_volume_fraction;
            eobj["converged"] = et.converged;
            eobj["iterations"] = et.iterations;
            eobj["residual_norm"] = et.residual_norm;
            if (m_physics.bulk_property != 1.0 && std::isfinite(et.deff_ratio)) {
                eobj[m_physics.eff_property_label] = m_physics.effectiveProperty(et.deff_ratio);
            }
        }

        // D_eff tensor (from homogenization)
        if (m_has_deff_tensor) {
            auto& tensor_obj = oi["deff_tensor"];
            const char* labels[AMREX_SPACEDIM] = {AMREX_D_DECL("X", "Y", "Z")};
            for (int r = 0; r < AMREX_SPACEDIM; ++r) {
                for (int c = 0; c < AMREX_SPACEDIM; ++c) {
                    std::string key = std::string(labels[r]) + std::string(labels[c]);
                    tensor_obj[key] = m_deff_tensor[r][c];
                }
            }
        }

        // --- microstructure block: additional geometric parameters ---
        buildMicrostructureBlock(oi);

        // --- units block: SI unit annotations (BattINFO-aligned) ---
        buildUnitsBlock(j);

        // --- bpx block: BPX-compatible electrode fragment ---
        if (!m_bpx_electrode.empty()) {
            buildBPXBlock(j);
        }

        // --- provenance block: metadata passthrough for BDF/Faraday Engine ---
        if (!m_sample_id.empty() || !m_provenance_uri.empty()) {
            auto& prov = j["provenance"];
            if (!m_sample_id.empty()) {
                prov["sample_id"] = m_sample_id;
            }
            if (!m_provenance_uri.empty()) {
                prov["provenance_uri"] = m_provenance_uri;
            }
        }

        return j;
    }

    // --- Write JSON to file ---
    bool write(const std::string& filepath) const {
        std::ofstream ofs(filepath);
        if (!ofs.is_open()) {
            return false;
        }
        ofs << buildJSON().dump(2) << "\n";
        ofs.close();
        return true;
    }

private:
#ifndef OPENIMPALA_VERSION_STRING
#define OPENIMPALA_VERSION_STRING "5.5.0"
#endif
    static constexpr const char* OPENIMPALA_VERSION = OPENIMPALA_VERSION_STRING;

    struct DirectionFluxStats {
        Real mean_magnitude = 0.0;
        Real max_magnitude = 0.0;
        Real std_magnitude = 0.0;
        std::vector<Real> histogram_edges;
        std::vector<long long> histogram_counts;
    };

    // Physics configuration
    PhysicsConfig m_physics;
    std::string m_input_file;
    int m_phase_id = 0;

    // Grid info
    int m_nx = 0;
    int m_ny = 0;
    int m_nz = 0;
    int m_box_size = 0;

    // Solver info
    std::string m_solver;
    bool m_converged = false;

    // Provenance passthrough
    std::string m_sample_id;
    std::string m_provenance_uri;

    // Results
    Real m_volume_fraction = 0.0;
    std::map<std::string, Real> m_deff_ratios;
    std::map<std::string, DirectionFluxStats> m_flux_stats;
    std::map<std::string, CertifiedBoundsJSONData> m_certified_bounds;
    std::map<std::string, ElectrodeTortuosityJSONData> m_electrode_tortuosity;

    // BPX electrode type (empty = no BPX fragment)
    std::string m_bpx_electrode;

    // Microstructure parameters
    Real m_ssa = 0.0;
    bool m_has_ssa = false;
    Real m_ssa_raw = 0.0;
    bool m_has_ssa_raw = false;
    Real m_ssa_active = 0.0;
    Real m_ssa_active_raw = 0.0;
    std::string m_ssa_active_dir;
    bool m_has_ssa_active = false;
    std::map<int, Real> m_phase_vfs;
    Real m_macro_thickness = 0.0;
    Real m_macro_cross_section = 0.0;
    Real m_macro_volume = 0.0;
    bool m_has_macro = false;
    std::map<std::string, std::vector<Real>> m_tt_profiles;
    Real m_solid_bruggeman = 0.0;
    bool m_has_solid_bruggeman = false;
    Real m_psd_mean_radius = 0.0;
    int m_psd_num_particles = 0;
    std::vector<Real> m_psd_radii;
    bool m_has_psd = false;
    Real m_voxel_size_m = 0.0;

    // D_eff tensor (from homogenization)
    Real m_deff_tensor[AMREX_SPACEDIM][AMREX_SPACEDIM] = {};
    bool m_has_deff_tensor = false;

    // --- Build microstructure parameters block ---
    void buildMicrostructureBlock(nlohmann::ordered_json& oi) const {
        if (!m_has_ssa && !m_has_ssa_raw && !m_has_ssa_active && m_phase_vfs.empty() &&
            !m_has_macro && m_tt_profiles.empty() && !m_has_solid_bruggeman && !m_has_psd) {
            return;
        }

        auto& ms = oi["microstructure"];

        if (m_has_ssa) {
            ms["specific_surface_area"] = m_ssa;
        }
        if (m_has_ssa_raw) {
            ms["specific_surface_area_raw"] = m_ssa_raw;
        }
        if (m_has_ssa_active) {
            ms["active_specific_surface_area"] = m_ssa_active;
            ms["active_specific_surface_area_raw"] = m_ssa_active_raw;
            if (!m_ssa_active_dir.empty()) {
                ms["active_ssa_direction"] = m_ssa_active_dir;
            }
        }

        if (!m_phase_vfs.empty()) {
            auto& pvf = ms["phase_volume_fractions"];
            for (const auto& [pid, vf] : m_phase_vfs) {
                pvf[std::to_string(pid)] = vf;
            }
        }

        if (m_has_macro) {
            auto& mg = ms["macro_geometry"];
            mg["thickness_voxels"] = m_macro_thickness;
            mg["cross_section_voxels"] = m_macro_cross_section;
            mg["total_volume_voxels"] = m_macro_volume;
        }

        if (!m_tt_profiles.empty()) {
            auto& ttp = ms["through_thickness_profiles"];
            for (const auto& [dir, profile] : m_tt_profiles) {
                ttp[dir]["volume_fraction"] = profile;
            }
        }

        if (m_has_solid_bruggeman) {
            ms["solid_phase_bruggeman"] = m_solid_bruggeman;
        }

        if (m_has_psd) {
            auto& psd = ms["particle_size"];
            psd["mean_radius_voxels"] = m_psd_mean_radius;
            psd["num_particles"] = m_psd_num_particles;
            psd["radii_voxels"] = m_psd_radii;
        }

        if (m_voxel_size_m > 0.0) {
            ms["voxel_size_m"] = m_voxel_size_m;
        }
    }

    // --- Build BattINFO-aligned SI unit annotations ---
    void buildUnitsBlock(nlohmann::ordered_json& j) const {
        auto& u = j["units"];
        u["volume_fraction"] = "1";
        u["tortuosity"] = "1";

        if (m_physics.type == PhysicsType::Diffusion) {
            u[m_physics.ratio_label] = "1";
        } else if (m_physics.type == PhysicsType::ElectricalConductivity) {
            u[m_physics.ratio_label] = "1";
            u["formation_factor"] = "1";
            if (m_physics.bulk_property != 1.0) {
                u[m_physics.eff_property_label] = "S.m-1";
            }
        } else if (m_physics.type == PhysicsType::ThermalConductivity) {
            u[m_physics.ratio_label] = "1";
            if (m_physics.bulk_property != 1.0) {
                u[m_physics.eff_property_label] = "W.m-1.K-1";
            }
        } else if (m_physics.type == PhysicsType::DielectricPermittivity) {
            u[m_physics.ratio_label] = "1";
            if (m_physics.bulk_property != 1.0) {
                u[m_physics.eff_property_label] = "F.m-1";
            }
        } else if (m_physics.type == PhysicsType::MagneticPermeability) {
            u[m_physics.ratio_label] = "1";
            if (m_physics.bulk_property != 1.0) {
                u[m_physics.eff_property_label] = "H.m-1";
            }
        }
    }

    /// Compute mean D_eff_ratio across all computed directions.
    Real meanDeffRatio() const {
        if (m_deff_ratios.empty())
            return 0.0;
        Real sum = 0.0;
        for (const auto& entry : m_deff_ratios) {
            sum += entry.second;
        }
        return sum / static_cast<Real>(m_deff_ratios.size());
    }

    /// Compute Bruggeman exponent from transport efficiency and porosity:
    ///   transport_efficiency = porosity^b  =>  b = log(TE) / log(porosity)
    /// Returns 0.0 if porosity or transport efficiency is non-positive (undefined).
    static Real bruggeman(Real transport_efficiency, Real porosity) {
        if (porosity <= 0.0 || porosity >= 1.0 || transport_efficiency <= 0.0) {
            return 0.0;
        }
        return std::log(transport_efficiency) / std::log(porosity);
    }

    /// Capitalise first letter: "negative" -> "Negative"
    static std::string capitalise(const std::string& s) {
        if (s.empty())
            return s;
        std::string out = s;
        out[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(out[0])));
        return out;
    }

    // --- Build BPX-compatible electrode fragment ---
    //
    // BPX key names follow the Faraday Institution BPX standard:
    //   https://github.com/FaradayInstitution/BPX
    //
    // Key relationships:
    //   transport_efficiency = D_eff / D_bulk = D_eff_ratio  (OpenImpala output)
    //   Bruggeman exponent b: transport_efficiency = porosity^b
    //   porosity = volume_fraction (of the conducting/electrolyte phase)
    //
    // The fragment uses the *mean* transport efficiency across computed
    // directions, since BPX is inherently isotropic. Per-direction values
    // are available in the openimpala block for anisotropic workflows.
    void buildBPXBlock(nlohmann::ordered_json& j) const {
        std::string prefix = (m_bpx_electrode == "separator")
                                 ? "Separator"
                                 : (capitalise(m_bpx_electrode) + " electrode");

        Real mean_te = meanDeffRatio();
        Real mean_tau = m_physics.tortuosityFactor(mean_te, m_volume_fraction);
        Real b = bruggeman(mean_te, m_volume_fraction);

        auto& bpx = j["bpx"];
        bpx["_comment"] = "BPX-compatible fragment. Merge into a full BPX file for PyBaMM import.";
        bpx["electrode"] = m_bpx_electrode;

        auto& params = bpx["Parameterisation"][prefix];
        params["Porosity"] = m_volume_fraction;
        params["Transport efficiency"] = mean_te;
        params["Bruggeman coefficient (electrolyte)"] = b;

        // Microstructure parameters in BPX
        if (m_has_solid_bruggeman) {
            params["Bruggeman coefficient (electrode)"] = m_solid_bruggeman;
        }
        if (m_has_psd && m_voxel_size_m > 0.0) {
            params["Particle radius [m]"] = m_psd_mean_radius * m_voxel_size_m;
        }
        if (m_has_macro && m_voxel_size_m > 0.0) {
            const char* thick_key =
                (m_bpx_electrode == "separator") ? "Thickness [m]" : "Electrode thickness [m]";
            params[thick_key] = m_macro_thickness * m_voxel_size_m;
        }

        // Per-direction transport efficiencies (BPX extension — not in base spec)
        if (m_deff_ratios.size() > 1) {
            auto& aniso = bpx["anisotropic"];
            aniso["_comment"] = "Per-direction values (extension, not in base BPX spec)";
            for (const auto& [dir, ratio] : m_deff_ratios) {
                aniso["transport_efficiency"][dir] = ratio;
                aniso["tortuosity"][dir] = m_physics.tortuosityFactor(ratio, m_volume_fraction);
            }
            aniso["mean_tortuosity"] = mean_tau;
        }
    }
};

} // namespace OpenImpala

#endif // RESULTSJSON_H

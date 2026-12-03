// Unit tests for ResultsJSON — runs without AMReX, MPI, or HYPRE.
// OPENIMPALA_UNIT_TEST is defined via target_compile_definitions in CMakeLists.txt.
#include "ResultsJSON.H"

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

using Catch::Approx;
using namespace OpenImpala;

// ============================================================================
// Helper: build a PhysicsConfig for testing
// ============================================================================
static PhysicsConfig makeConfig(const std::string& type_str, double bulk = 1.0) {
    PhysicsConfig cfg;
    cfg.bulk_property = bulk;
    REQUIRE(PhysicsConfig::fromTypeString(type_str, cfg));
    return cfg;
}

// ============================================================================
// Basic JSON structure
// ============================================================================
TEST_CASE("ResultsJSON produces valid JSON with openimpala block", "[ResultsJSON][structure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setInputFile("test.tif");
    writer.setPhaseId(1);
    writer.setGridInfo(100, 100, 100, 32);
    writer.setSolverInfo("FlexGMRES", true);
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();

    REQUIRE(j.contains("openimpala"));
    auto& oi = j["openimpala"];
    CHECK(oi["version"].get<std::string>() == OPENIMPALA_VERSION_STRING);
    CHECK(oi["physics_type"].get<std::string>() == "Diffusion");
    CHECK(oi["input_file"].get<std::string>() == "test.tif");
    CHECK(oi["phase_id"].get<int>() == 1);
    CHECK(oi["solver"].get<std::string>() == "FlexGMRES");
    CHECK(oi["converged"].get<bool>() == true);
    CHECK(oi["volume_fraction"].get<double>() == Approx(0.35));
}

TEST_CASE("ResultsJSON grid info is correct", "[ResultsJSON][structure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setGridInfo(128, 64, 256, 16);

    auto j = writer.buildJSON();
    auto& grid = j["openimpala"]["grid"];

    CHECK(grid["nx"].get<int>() == 128);
    CHECK(grid["ny"].get<int>() == 64);
    CHECK(grid["nz"].get<int>() == 256);
    CHECK(grid["box_size"].get<int>() == 16);
}

// ============================================================================
// Direction results
// ============================================================================
TEST_CASE("ResultsJSON includes per-direction results", "[ResultsJSON][results]") {
    ResultsJSON writer;
    auto cfg = makeConfig("diffusion");
    writer.setPhysicsConfig(cfg);
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);
    writer.addDirectionResult("Y", 0.11);
    writer.addDirectionResult("Z", 0.13);

    auto j = writer.buildJSON();
    auto& results = j["openimpala"]["results"];

    REQUIRE(results.contains("X"));
    REQUIRE(results.contains("Y"));
    REQUIRE(results.contains("Z"));

    CHECK(results["X"]["Deff_ratio"].get<double>() == Approx(0.12));
    CHECK(results["Y"]["Deff_ratio"].get<double>() == Approx(0.11));
    CHECK(results["Z"]["Deff_ratio"].get<double>() == Approx(0.13));

    // Check tortuosity is computed correctly: vf / D_eff_ratio
    CHECK(results["X"]["tortuosity"].get<double>() == Approx(0.35 / 0.12));
    CHECK(results["Y"]["tortuosity"].get<double>() == Approx(0.35 / 0.11));
}

TEST_CASE("ResultsJSON omits effective property when bulk == 1.0", "[ResultsJSON][results]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion", 1.0));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();
    auto& x_result = j["openimpala"]["results"]["X"];

    CHECK_FALSE(x_result.contains("EffectiveDiffusivity"));
    CHECK_FALSE(j["openimpala"].contains("bulk_property"));
}

TEST_CASE("ResultsJSON includes effective property when bulk != 1.0", "[ResultsJSON][results]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("electrical_conductivity", 5.96e7));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();
    auto& oi = j["openimpala"];
    auto& x_result = oi["results"]["X"];

    CHECK(oi["bulk_property"].get<double>() == Approx(5.96e7));
    CHECK(oi["bulk_property_label"].get<std::string>() == "sigma_bulk");
    CHECK(x_result["EffectiveConductivity"].get<double>() == Approx(0.12 * 5.96e7));
    CHECK(x_result["formation_factor"].get<double>() == Approx(1.0 / 0.12));
}

TEST_CASE("ResultsJSON formation_factor only for electrical conductivity",
          "[ResultsJSON][results]") {
    for (const auto& type : {"diffusion", "thermal_conductivity"}) {
        DYNAMIC_SECTION("type=" << type) {
            ResultsJSON writer;
            writer.setPhysicsConfig(makeConfig(type, 2.0));
            writer.setVolumeFraction(0.35);
            writer.addDirectionResult("X", 0.12);

            auto j = writer.buildJSON();
            CHECK_FALSE(j["openimpala"]["results"]["X"].contains("formation_factor"));
        }
    }
}

// ============================================================================
// Provenance passthrough
// ============================================================================
TEST_CASE("ResultsJSON includes provenance when provided", "[ResultsJSON][provenance]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setProvenance("CT-2024-0042", "https://faraday.ac.uk/samples/CT-2024-0042");

    auto j = writer.buildJSON();

    REQUIRE(j.contains("provenance"));
    CHECK(j["provenance"]["sample_id"].get<std::string>() == "CT-2024-0042");
    CHECK(j["provenance"]["provenance_uri"].get<std::string>() ==
          "https://faraday.ac.uk/samples/CT-2024-0042");
}

TEST_CASE("ResultsJSON omits provenance when not provided", "[ResultsJSON][provenance]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));

    auto j = writer.buildJSON();
    CHECK_FALSE(j.contains("provenance"));
}

TEST_CASE("ResultsJSON includes partial provenance", "[ResultsJSON][provenance]") {
    SECTION("sample_id only") {
        ResultsJSON writer;
        writer.setPhysicsConfig(makeConfig("diffusion"));
        writer.setProvenance("CT-2024-0042", "");

        auto j = writer.buildJSON();
        REQUIRE(j.contains("provenance"));
        CHECK(j["provenance"].contains("sample_id"));
        CHECK_FALSE(j["provenance"].contains("provenance_uri"));
    }

    SECTION("uri only") {
        ResultsJSON writer;
        writer.setPhysicsConfig(makeConfig("diffusion"));
        writer.setProvenance("", "https://example.com/sample/123");

        auto j = writer.buildJSON();
        REQUIRE(j.contains("provenance"));
        CHECK_FALSE(j["provenance"].contains("sample_id"));
        CHECK(j["provenance"].contains("provenance_uri"));
    }
}

// ============================================================================
// All physics types produce valid JSON
// ============================================================================
TEST_CASE("ResultsJSON works for all physics types", "[ResultsJSON][physics]") {
    const std::vector<std::pair<std::string, std::string>> types = {
        {"diffusion", "Diffusion"},
        {"electrical_conductivity", "Electrical Conductivity"},
        {"thermal_conductivity", "Thermal Conductivity"},
        {"dielectric_permittivity", "Dielectric Permittivity"},
        {"magnetic_permeability", "Magnetic Permeability"}};

    for (const auto& [type_str, expected_name] : types) {
        DYNAMIC_SECTION("type=" << type_str) {
            ResultsJSON writer;
            writer.setPhysicsConfig(makeConfig(type_str, 2.5));
            writer.setInputFile("sample.tif");
            writer.setPhaseId(0);
            writer.setGridInfo(32, 32, 32, 16);
            writer.setSolverInfo("FlexGMRES", true);
            writer.setVolumeFraction(0.4);
            writer.addDirectionResult("X", 0.15);
            writer.addDirectionResult("Y", 0.14);
            writer.addDirectionResult("Z", 0.16);

            auto j = writer.buildJSON();
            CHECK(j["openimpala"]["physics_type"].get<std::string>() == expected_name);
            CHECK(j["openimpala"]["results"].size() == 3);

            // Verify JSON serializes without errors
            std::string serialized = j.dump(2);
            CHECK(serialized.size() > 0);

            // Verify it round-trips
            auto parsed = nlohmann::json::parse(serialized);
            CHECK(parsed["openimpala"]["physics_type"] == expected_name);
        }
    }
}

// ============================================================================
// File writing
// ============================================================================
TEST_CASE("ResultsJSON write() creates valid JSON file", "[ResultsJSON][file]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setInputFile("test.tif");
    writer.setPhaseId(1);
    writer.setGridInfo(100, 100, 100, 32);
    writer.setSolverInfo("FlexGMRES", true);
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);
    writer.setProvenance("SAMPLE-001", "");

    std::string test_path = "/tmp/openimpala_test_results.json";
    REQUIRE(writer.write(test_path));

    // Read it back and parse
    std::ifstream ifs(test_path);
    REQUIRE(ifs.is_open());
    auto j = nlohmann::json::parse(ifs);

    CHECK(j["openimpala"]["input_file"] == "test.tif");
    CHECK(j["openimpala"]["results"]["X"]["Deff_ratio"].get<double>() == Approx(0.12));
    CHECK(j["provenance"]["sample_id"] == "SAMPLE-001");

    // Cleanup
    std::filesystem::remove(test_path);
}

TEST_CASE("ResultsJSON write() returns false for invalid path", "[ResultsJSON][file]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));

    CHECK_FALSE(writer.write("/nonexistent/directory/results.json"));
}

// ============================================================================
// Numerical precision
// ============================================================================
TEST_CASE("ResultsJSON preserves numerical precision", "[ResultsJSON][precision]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.352481697);
    writer.addDirectionResult("X", 4.12345678901e-01);

    auto j = writer.buildJSON();

    // JSON should preserve at least 9 significant digits
    double vf = j["openimpala"]["volume_fraction"].get<double>();
    double ratio = j["openimpala"]["results"]["X"]["Deff_ratio"].get<double>();

    CHECK(vf == Approx(0.352481697).epsilon(1e-9));
    CHECK(ratio == Approx(4.12345678901e-01).epsilon(1e-9));
}

// ============================================================================
// SI unit annotations (BattINFO-aligned)
// ============================================================================
TEST_CASE("ResultsJSON always includes units block", "[ResultsJSON][units]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();
    REQUIRE(j.contains("units"));
    auto& u = j["units"];

    CHECK(u["volume_fraction"].get<std::string>() == "1");
    CHECK(u["tortuosity"].get<std::string>() == "1");
    CHECK(u["Deff_ratio"].get<std::string>() == "1");
}

TEST_CASE("ResultsJSON units block includes SI units for conductivity", "[ResultsJSON][units]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("electrical_conductivity", 5.96e7));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();
    auto& u = j["units"];

    CHECK(u["sigma_eff_ratio"].get<std::string>() == "1");
    CHECK(u["formation_factor"].get<std::string>() == "1");
    CHECK(u["EffectiveConductivity"].get<std::string>() == "S.m-1");
}

TEST_CASE("ResultsJSON units block includes SI units for thermal", "[ResultsJSON][units]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("thermal_conductivity", 2.0));

    auto j = writer.buildJSON();
    CHECK(j["units"]["EffectiveThermalConductivity"].get<std::string>() == "W.m-1.K-1");
}

TEST_CASE("ResultsJSON units omits effective property unit when bulk == 1",
          "[ResultsJSON][units]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("thermal_conductivity", 1.0));

    auto j = writer.buildJSON();
    CHECK_FALSE(j["units"].contains("EffectiveThermalConductivity"));
}

// ============================================================================
// BPX electrode fragment
// ============================================================================
TEST_CASE("ResultsJSON omits bpx block when no electrode set", "[ResultsJSON][bpx]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();
    CHECK_FALSE(j.contains("bpx"));
}

TEST_CASE("ResultsJSON emits BPX fragment for negative electrode", "[ResultsJSON][bpx]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.254);
    writer.addDirectionResult("X", 0.128);
    writer.addDirectionResult("Y", 0.130);
    writer.addDirectionResult("Z", 0.126);
    writer.setBPXElectrode("negative");

    auto j = writer.buildJSON();

    REQUIRE(j.contains("bpx"));
    auto& bpx = j["bpx"];
    CHECK(bpx["electrode"].get<std::string>() == "negative");

    // Check BPX Parameterisation structure
    REQUIRE(bpx.contains("Parameterisation"));
    REQUIRE(bpx["Parameterisation"].contains("Negative electrode"));
    auto& params = bpx["Parameterisation"]["Negative electrode"];

    // Porosity = volume_fraction
    CHECK(params["Porosity"].get<double>() == Approx(0.254));

    // Transport efficiency = mean D_eff_ratio
    double mean_te = (0.128 + 0.130 + 0.126) / 3.0;
    CHECK(params["Transport efficiency"].get<double>() == Approx(mean_te));

    // Bruggeman coefficient = log(mean_te) / log(porosity)
    double expected_b = std::log(mean_te) / std::log(0.254);
    CHECK(params["Bruggeman coefficient (electrolyte)"].get<double>() == Approx(expected_b));
}

TEST_CASE("ResultsJSON BPX works for positive electrode", "[ResultsJSON][bpx]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.15);
    writer.setBPXElectrode("positive");

    auto j = writer.buildJSON();
    REQUIRE(j["bpx"]["Parameterisation"].contains("Positive electrode"));

    auto& params = j["bpx"]["Parameterisation"]["Positive electrode"];
    CHECK(params["Porosity"].get<double>() == Approx(0.35));
    CHECK(params["Transport efficiency"].get<double>() == Approx(0.15));
}

TEST_CASE("ResultsJSON BPX works for separator", "[ResultsJSON][bpx]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.42);
    writer.addDirectionResult("X", 0.21);
    writer.setMacroGeometry(50.0, 400.0, 20000.0);
    writer.setVoxelSize(0.5e-6);
    writer.setBPXElectrode("separator");

    auto j = writer.buildJSON();
    REQUIRE(j["bpx"]["Parameterisation"].contains("Separator"));

    auto& params = j["bpx"]["Parameterisation"]["Separator"];
    CHECK(params["Porosity"].get<double>() == Approx(0.42));
    CHECK(params["Transport efficiency"].get<double>() == Approx(0.21));
    CHECK(params["Thickness [m]"].get<double>() == Approx(50.0 * 0.5e-6));
}

TEST_CASE("ResultsJSON BPX includes anisotropic data for multi-direction", "[ResultsJSON][bpx]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.30);
    writer.addDirectionResult("X", 0.10);
    writer.addDirectionResult("Y", 0.08);
    writer.addDirectionResult("Z", 0.12);
    writer.setBPXElectrode("negative");

    auto j = writer.buildJSON();

    REQUIRE(j["bpx"].contains("anisotropic"));
    auto& aniso = j["bpx"]["anisotropic"];
    CHECK(aniso["transport_efficiency"]["X"].get<double>() == Approx(0.10));
    CHECK(aniso["transport_efficiency"]["Y"].get<double>() == Approx(0.08));
    CHECK(aniso["transport_efficiency"]["Z"].get<double>() == Approx(0.12));

    // Tortuosity per direction = vf / D_eff_ratio
    CHECK(aniso["tortuosity"]["X"].get<double>() == Approx(0.30 / 0.10));
    CHECK(aniso["tortuosity"]["Y"].get<double>() == Approx(0.30 / 0.08));
    CHECK(aniso["tortuosity"]["Z"].get<double>() == Approx(0.30 / 0.12));

    // Mean tortuosity
    double mean_te = (0.10 + 0.08 + 0.12) / 3.0;
    CHECK(aniso["mean_tortuosity"].get<double>() == Approx(0.30 / mean_te));
}

TEST_CASE("ResultsJSON BPX omits anisotropic for single direction", "[ResultsJSON][bpx]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.30);
    writer.addDirectionResult("X", 0.10);
    writer.setBPXElectrode("negative");

    auto j = writer.buildJSON();
    CHECK_FALSE(j["bpx"].contains("anisotropic"));
}

TEST_CASE("ResultsJSON BPX Bruggeman handles edge cases", "[ResultsJSON][bpx]") {
    SECTION("zero volume fraction yields Bruggeman = 0") {
        ResultsJSON writer;
        writer.setPhysicsConfig(makeConfig("diffusion"));
        writer.setVolumeFraction(0.0);
        writer.addDirectionResult("X", 0.12);
        writer.setBPXElectrode("negative");

        auto j = writer.buildJSON();
        CHECK(j["bpx"]["Parameterisation"]["Negative electrode"]
               ["Bruggeman coefficient (electrolyte)"]
                   .get<double>() == Approx(0.0));
    }

    SECTION("volume fraction = 1 yields Bruggeman = 0") {
        ResultsJSON writer;
        writer.setPhysicsConfig(makeConfig("diffusion"));
        writer.setVolumeFraction(1.0);
        writer.addDirectionResult("X", 0.12);
        writer.setBPXElectrode("negative");

        auto j = writer.buildJSON();
        CHECK(j["bpx"]["Parameterisation"]["Negative electrode"]
               ["Bruggeman coefficient (electrolyte)"]
                   .get<double>() == Approx(0.0));
    }
}

// ============================================================================
// Microstructure parameters
// ============================================================================
TEST_CASE("ResultsJSON includes SSA in microstructure block", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setSpecificSurfaceArea(0.0625);

    auto j = writer.buildJSON();
    REQUIRE(j["openimpala"].contains("microstructure"));
    CHECK(j["openimpala"]["microstructure"]["specific_surface_area"].get<double>() ==
          Approx(0.0625));
}

TEST_CASE("ResultsJSON includes both raw and corrected SSA", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setSpecificSurfaceArea(0.042);
    writer.setSpecificSurfaceAreaRaw(0.0625);

    auto j = writer.buildJSON();
    REQUIRE(j["openimpala"].contains("microstructure"));
    CHECK(j["openimpala"]["microstructure"]["specific_surface_area"].get<double>() ==
          Approx(0.042));
    CHECK(j["openimpala"]["microstructure"]["specific_surface_area_raw"].get<double>() ==
          Approx(0.0625));
}

TEST_CASE("ResultsJSON includes multi-phase volume fractions", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setMultiPhaseVolumeFractions({{0, 0.35}, {1, 0.50}, {2, 0.15}});

    auto j = writer.buildJSON();
    auto& pvf = j["openimpala"]["microstructure"]["phase_volume_fractions"];
    CHECK(pvf["0"].get<double>() == Approx(0.35));
    CHECK(pvf["1"].get<double>() == Approx(0.50));
    CHECK(pvf["2"].get<double>() == Approx(0.15));
}

TEST_CASE("ResultsJSON includes macro geometry", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setMacroGeometry(300.0, 20000.0, 6000000.0);

    auto j = writer.buildJSON();
    auto& mg = j["openimpala"]["microstructure"]["macro_geometry"];
    CHECK(mg["thickness_voxels"].get<double>() == Approx(300.0));
    CHECK(mg["cross_section_voxels"].get<double>() == Approx(20000.0));
    CHECK(mg["total_volume_voxels"].get<double>() == Approx(6000000.0));
}

TEST_CASE("ResultsJSON includes through-thickness profile", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    std::vector<double> profile = {0.3, 0.35, 0.32, 0.28};
    writer.setThroughThicknessProfile("Z", profile);

    auto j = writer.buildJSON();
    auto& ttp = j["openimpala"]["microstructure"]["through_thickness_profiles"]["Z"];
    auto vf = ttp["volume_fraction"].get<std::vector<double>>();
    REQUIRE(vf.size() == 4);
    CHECK(vf[0] == Approx(0.3));
    CHECK(vf[3] == Approx(0.28));
}

TEST_CASE("ResultsJSON includes solid-phase Bruggeman", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setSolidPhaseBruggeman(2.5);

    auto j = writer.buildJSON();
    CHECK(j["openimpala"]["microstructure"]["solid_phase_bruggeman"].get<double>() == Approx(2.5));
}

TEST_CASE("ResultsJSON includes PSD", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setParticleSizeDistribution(12.3, 147, {8.1, 9.3, 10.2});

    auto j = writer.buildJSON();
    auto& psd = j["openimpala"]["microstructure"]["particle_size"];
    CHECK(psd["mean_radius_voxels"].get<double>() == Approx(12.3));
    CHECK(psd["num_particles"].get<int>() == 147);
    auto radii = psd["radii_voxels"].get<std::vector<double>>();
    REQUIRE(radii.size() == 3);
    CHECK(radii[0] == Approx(8.1));
}

TEST_CASE("ResultsJSON omits microstructure block when no params set",
          "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);

    auto j = writer.buildJSON();
    CHECK_FALSE(j["openimpala"].contains("microstructure"));
}

TEST_CASE("ResultsJSON BPX includes microstructure params with voxel size",
          "[ResultsJSON][bpx][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.35);
    writer.addDirectionResult("X", 0.12);
    writer.setBPXElectrode("negative");
    writer.setSolidPhaseBruggeman(2.5);
    writer.setParticleSizeDistribution(12.3, 147, {8.1, 9.3, 10.2});
    writer.setMacroGeometry(300.0, 20000.0, 6000000.0);
    writer.setVoxelSize(0.5e-6);

    auto j = writer.buildJSON();
    auto& params = j["bpx"]["Parameterisation"]["Negative electrode"];
    CHECK(params["Bruggeman coefficient (electrode)"].get<double>() == Approx(2.5));
    CHECK(params["Particle radius [m]"].get<double>() == Approx(12.3 * 0.5e-6));
    CHECK(params["Electrode thickness [m]"].get<double>() == Approx(300.0 * 0.5e-6));
}

TEST_CASE("ResultsJSON includes voxel_size_m in microstructure", "[ResultsJSON][microstructure]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVoxelSize(0.5e-6);
    writer.setSpecificSurfaceArea(0.0625);

    auto j = writer.buildJSON();
    CHECK(j["openimpala"]["microstructure"]["voxel_size_m"].get<double>() == Approx(0.5e-6));
}

// ============================================================================
// Full round-trip with all features
// ============================================================================
TEST_CASE("ResultsJSON full round-trip with BPX and provenance", "[ResultsJSON][integration]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("electrical_conductivity", 5.96e7));
    writer.setInputFile("electrode_scan.h5");
    writer.setPhaseId(1);
    writer.setGridInfo(256, 256, 256, 64);
    writer.setSolverInfo("FlexGMRES", true);
    writer.setVolumeFraction(0.254);
    writer.addDirectionResult("X", 0.128);
    writer.addDirectionResult("Y", 0.130);
    writer.addDirectionResult("Z", 0.126);
    writer.setProvenance("CT-2024-0042", "https://faraday.ac.uk/samples/CT-2024-0042");
    writer.setBPXElectrode("negative");

    std::string test_path = "/tmp/openimpala_test_full.json";
    REQUIRE(writer.write(test_path));

    // Parse it back
    std::ifstream ifs(test_path);
    auto j = nlohmann::json::parse(ifs);

    // All top-level blocks present
    CHECK(j.contains("openimpala"));
    CHECK(j.contains("units"));
    CHECK(j.contains("bpx"));
    CHECK(j.contains("provenance"));

    // Spot-check values
    CHECK(j["openimpala"]["physics_type"] == "Electrical Conductivity");
    CHECK(j["units"]["EffectiveConductivity"] == "S.m-1");
    CHECK(j["bpx"]["electrode"] == "negative");
    CHECK(j["provenance"]["sample_id"] == "CT-2024-0042");

    std::filesystem::remove(test_path);
}

// ============================================================================
// v5.2.0: Flux magnitude statistics and participating active SSA
// ============================================================================
TEST_CASE("ResultsJSON serializes per-direction flux_stats and active SSA", "[ResultsJSON][v520]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.42);
    writer.addDirectionResult("X", 0.18);
    writer.setDirectionFluxStats("X", 0.31, 2.45, 0.27, {0.0, 1.0, 2.5}, {120LL, 35LL});
    writer.setSpecificSurfaceArea(0.085);
    writer.setSpecificSurfaceAreaRaw(0.112);
    writer.setActiveSpecificSurfaceArea(0.064, 0.084, "X");

    auto j = writer.buildJSON();
    const auto& x_res = j["openimpala"]["results"]["X"];
    REQUIRE(x_res.contains("flux_stats"));
    CHECK(x_res["flux_stats"]["mean_magnitude"].get<double>() == Approx(0.31));
    CHECK(x_res["flux_stats"]["max_magnitude"].get<double>() == Approx(2.45));
    CHECK(x_res["flux_stats"]["std_magnitude"].get<double>() == Approx(0.27));
    CHECK(x_res["flux_stats"]["histogram_edges"].size() == 3);
    CHECK(x_res["flux_stats"]["histogram_counts"].size() == 2);
    CHECK(x_res["flux_stats"]["histogram_counts"][0].get<long long>() == 120LL);

    const auto& ms = j["openimpala"]["microstructure"];
    CHECK(ms["active_specific_surface_area"].get<double>() == Approx(0.064));
    CHECK(ms["active_specific_surface_area_raw"].get<double>() == Approx(0.084));
    CHECK(ms["active_ssa_direction"].get<std::string>() == "X");
}

// ============================================================================
// v5.3.0: Certified greyscale bounds & segmented point estimate
// ============================================================================
TEST_CASE("ResultsJSON serializes certified_bounds and segmented_point_estimate",
          "[ResultsJSON][v530]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion"));
    writer.setVolumeFraction(0.28);
    writer.addDirectionResult("Z", 0.14);

    ResultsJSON::CertifiedBoundsJSONData cb;
    cb.j_lower = 0.0;
    cb.j_upper = 0.215;
    cb.primal_lower = 0.0;
    cb.primal_upper = 0.208;
    cb.phi_min = 0.24;
    cb.phi_max = 0.32;
    cb.tau_lower = 0.24 / 0.215;
    cb.tau_upper_finite = false;
    cb.dual_gap_rel_lower = 0.0;
    cb.dual_gap_rel_upper = 0.008;
    cb.solver_slack_lower = 0.0;
    cb.solver_slack_upper = 1.2e-11;
    cb.eps = 0.05;
    cb.sigma_ratio = 0.0;
    cb.refinement = 2;
    cb.psf_sigma_fine = 1.5;
    cb.fine_nx = 64;
    cb.fine_ny = 64;
    cb.fine_nz = 64;
    cb.coarse_nx = 32;
    cb.coarse_ny = 32;
    cb.coarse_nz = 32;
    cb.fista_iters_lower = 1;
    cb.fista_iters_upper = 40;
    writer.setDirectionCertifiedBounds("Z", cb);

    auto j = writer.buildJSON();
    const auto& z_res = j["openimpala"]["results"]["Z"];
    REQUIRE(z_res.contains("segmented_point_estimate"));
    CHECK(z_res["segmented_point_estimate"]["Deff_ratio"].get<double>() == Approx(0.14));
    CHECK(z_res["segmented_point_estimate"]["tortuosity"].get<double>() == Approx(0.28 / 0.14));

    REQUIRE(z_res.contains("certified_bounds"));
    const auto& cobj = z_res["certified_bounds"];
    CHECK(cobj["feasible"].get<bool>() == true);
    CHECK(cobj["feasibility_violation"].get<double>() == Approx(0.0));
    CHECK(cobj["J_lower"].get<double>() == Approx(0.0));
    CHECK(cobj["J_upper"].get<double>() == Approx(0.215));
    CHECK(cobj["phi_bounds"][0].get<double>() == Approx(0.24));
    CHECK(cobj["phi_bounds"][1].get<double>() == Approx(0.32));
    CHECK(cobj["tortuosity_interval"][0].get<double>() == Approx(0.24 / 0.215));
    CHECK(cobj["tortuosity_interval"][1].is_null());
    CHECK(cobj["eps"].get<double>() == Approx(0.05));
    CHECK(cobj["refinement"].get<int>() == 2);
    CHECK(cobj["fine_grid"][0].get<int>() == 64);
    CHECK(cobj["coarse_grid"][0].get<int>() == 32);
}

TEST_CASE("ResultsJSON emits null intervals when certified_bounds is infeasible",
          "[ResultsJSON][certified_bounds][v530]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion", 2.0e-9));
    writer.setVolumeFraction(0.30);
    writer.addDirectionResult("Z", 0.15);

    ResultsJSON::CertifiedBoundsJSONData cb;
    cb.feasible = false;
    cb.feasibility_violation = 0.084;
    cb.j_lower = std::numeric_limits<double>::quiet_NaN();
    cb.j_upper = std::numeric_limits<double>::quiet_NaN();
    cb.primal_lower = std::numeric_limits<double>::quiet_NaN();
    cb.primal_upper = std::numeric_limits<double>::quiet_NaN();
    cb.phi_min = std::numeric_limits<double>::quiet_NaN();
    cb.phi_max = std::numeric_limits<double>::quiet_NaN();
    cb.tau_lower = std::numeric_limits<double>::quiet_NaN();
    cb.tau_upper_finite = false;
    cb.eps = 0.002;
    cb.sigma_ratio = 0.01;
    cb.refinement = 1;
    cb.psf_sigma_fine = 1.5;
    cb.fine_nx = 16;
    cb.fine_ny = 16;
    cb.fine_nz = 16;
    cb.coarse_nx = 16;
    cb.coarse_ny = 16;
    cb.coarse_nz = 16;
    writer.setDirectionCertifiedBounds("Z", cb);

    auto j = writer.buildJSON();
    const auto& cobj = j["openimpala"]["results"]["Z"]["certified_bounds"];
    CHECK(cobj["feasible"].get<bool>() == false);
    CHECK(cobj["feasibility_violation"].get<double>() == Approx(0.084));
    CHECK(cobj["J_lower"].is_null());
    CHECK(cobj["J_upper"].is_null());
    CHECK(cobj["primal_lower"].is_null());
    CHECK(cobj["primal_upper"].is_null());
    CHECK(cobj["phi_bounds"][0].is_null());
    CHECK(cobj["phi_bounds"][1].is_null());
    CHECK(cobj["tortuosity_interval"][0].is_null());
    CHECK(cobj["tortuosity_interval"][1].is_null());
    CHECK(cobj["EffectiveDiffusivity_interval"][0].is_null());
    CHECK(cobj["EffectiveDiffusivity_interval"][1].is_null());
}

TEST_CASE("ResultsJSON emits electrode_tortuosity block with finite and blocked cases",
          "[ResultsJSON][electrode_tortuosity][v540]") {
    ResultsJSON writer;
    writer.setPhysicsConfig(makeConfig("diffusion", 2.0e-10));
    writer.setVolumeFraction(0.40);
    writer.addDirectionResult("Z", 0.20);

    ResultsJSON::ElectrodeTortuosityJSONData et_z;
    et_z.inlet = "lo";
    et_z.tortuosity = 1.6;
    et_z.deff_ratio = 0.225;
    et_z.open_volume_fraction = 0.36;
    et_z.through_volume_fraction = 0.30;
    et_z.dead_end_volume_fraction = 0.06;
    et_z.converged = true;
    et_z.iterations = 7;
    et_z.residual_norm = 3.2e-11;
    writer.setDirectionElectrodeTortuosity("Z", et_z);

    ResultsJSON::ElectrodeTortuosityJSONData et_x;
    et_x.inlet = "hi";
    et_x.source_mode = "interface_area";
    et_x.tortuosity = std::numeric_limits<double>::infinity();
    et_x.deff_ratio = 0.0;
    et_x.open_volume_fraction = 0.0;
    et_x.through_volume_fraction = 0.0;
    et_x.dead_end_volume_fraction = 0.0;
    et_x.converged = true;
    et_x.iterations = 0;
    et_x.residual_norm = 0.0;
    writer.setDirectionElectrodeTortuosity("X", et_x);

    auto j = writer.buildJSON();
    const auto& ez = j["openimpala"]["results"]["Z"]["electrode_tortuosity"];
    CHECK(ez["inlet"].get<std::string>() == "lo");
    CHECK(ez["source_mode"].get<std::string>() == "pore_volume");
    CHECK(ez["tortuosity"].get<double>() == Approx(1.6));
    CHECK(ez["Deff_ratio"].get<double>() == Approx(0.225));
    CHECK(ez["EffectiveDiffusivity"].get<double>() == Approx(0.225 * 2.0e-10));
    CHECK(ez["open_volume_fraction"].get<double>() == Approx(0.36));
    CHECK(ez["through_volume_fraction"].get<double>() == Approx(0.30));
    CHECK(ez["dead_end_volume_fraction"].get<double>() == Approx(0.06));
    CHECK(ez["converged"].get<bool>() == true);
    CHECK(ez["iterations"].get<int>() == 7);

    const auto& ex = j["openimpala"]["results"]["X"]["electrode_tortuosity"];
    CHECK(ex["inlet"].get<std::string>() == "hi");
    CHECK(ex["source_mode"].get<std::string>() == "interface_area");
    CHECK(ex["tortuosity"].is_null());
    CHECK(ex["Deff_ratio"].get<double>() == Approx(0.0));
}

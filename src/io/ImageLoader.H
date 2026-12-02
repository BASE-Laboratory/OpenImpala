/** @file ImageLoader.H
 *  @brief Loads 3D voxel images from multiple file formats and thresholds into phase data.
 *
 *  Consolidates file format detection, reader instantiation, and phase thresholding
 *  into a single utility. Supports TIFF, HDF5, and DAT formats (RAW files require
 *  RawReader directly due to needing explicit dimensions and data type). The output is always
 *  an amrex::iMultiFab containing integer phase IDs, ready for solver consumption.
 */
#ifndef IMAGE_LOADER_H
#define IMAGE_LOADER_H

#include <string>
#include <filesystem>

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_REAL.H>
#include <AMReX_iMultiFab.H>

namespace OpenImpala {

/** @brief Result of loading and thresholding a 3D image file.
 *
 *  Contains all the AMReX data structures needed to proceed with
 *  physics calculations: geometry, grid decomposition, and phase field.
 */
struct ImageData {
    amrex::Box domain_box;         ///< Domain bounding box
    amrex::Geometry geom;          ///< Geometry (periodic by default)
    amrex::BoxArray ba;            ///< Grid decomposition
    amrex::DistributionMapping dm; ///< MPI distribution
    amrex::iMultiFab mf_phase;     ///< Phase field (1 component, 1 ghost cell)
};

/** @brief Result of loading a 3D greyscale image normalised to [0, 1]. */
struct GreyscaleImageData {
    amrex::Box domain_box;
    amrex::Geometry geom;
    amrex::BoxArray ba;
    amrex::DistributionMapping dm;
    amrex::MultiFab mf_u;      ///< Normalised greyscale field u in [0, 1] (1 comp, 0 ghosts)
    double raw_base = 0.0;     ///< Raw intensity mapped to u = 0
    double raw_inv_span = 1.0; ///< Scale factor 1 / (u_phase1 - u_phase0) or 1 / default_scale
};

ImageData loadImage(const std::filesystem::path& filepath, const std::string& hdf5_dataset,
                    amrex::Real threshold_val, int box_size, int verbose = 1);

/** @brief Load a 3D greyscale image (.tif, .h5, .raw) directly into a normalised [0, 1] MultiFab.
 */
GreyscaleImageData loadGreyscaleImage(const std::filesystem::path& filepath,
                                      const std::string& hdf5_dataset, int box_size,
                                      amrex::Real u_phase0 = 0.0, amrex::Real u_phase1 = 0.0,
                                      int verbose = 1);

} // namespace OpenImpala

#endif // IMAGE_LOADER_H

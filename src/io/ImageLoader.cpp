/** @file ImageLoader.cpp
 *  @brief Implementation of the unified image loading and thresholding utility.
 */

#include "ImageLoader.H"
#include "TiffReader.H"
#include "DatReader.H"
#include "HDF5Reader.H"
#include "RawReader.H"

#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tiff.h>

namespace OpenImpala {

ImageData loadImage(const std::filesystem::path& filepath, const std::string& hdf5_dataset,
                    amrex::Real threshold_val, int box_size, int verbose) {
    ImageData result;

    if (!std::filesystem::exists(filepath)) {
        throw std::runtime_error("Input file does not exist: " + filepath.string());
    }

    if (verbose >= 1 && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "Reading image data from: " << filepath.string() << std::endl;
    }

    // Detect file format from extension
    std::string ext;
    if (filepath.has_extension()) {
        ext = filepath.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    } else {
        throw std::runtime_error("File has no extension: " + filepath.string());
    }

    // Phase mapping: voxels > threshold → 1, else → 0
    const int phase_active = 1;
    const int phase_inactive = 0;

    if (ext == ".tif" || ext == ".tiff") {
        TiffReader reader(filepath.string());
        if (!reader.isRead()) {
            throw std::runtime_error("TiffReader failed to read metadata.");
        }
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_phase.define(result.ba, result.dm, 1, 1);
        amrex::iMultiFab mf_temp(result.ba, result.dm, 1, 0);
        reader.threshold(threshold_val, phase_active, phase_inactive, mf_temp);
        amrex::Copy(result.mf_phase, mf_temp, 0, 0, 1, 0);

    } else if (ext == ".dat") {
        DatReader reader(filepath.string());
        if (!reader.isRead()) {
            throw std::runtime_error("DatReader failed to read metadata.");
        }
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_phase.define(result.ba, result.dm, 1, 1);
        amrex::iMultiFab mf_temp(result.ba, result.dm, 1, 0);
        reader.threshold(static_cast<DatReader::DataType>(threshold_val), phase_active,
                         phase_inactive, mf_temp);
        amrex::Copy(result.mf_phase, mf_temp, 0, 0, 1, 0);

    } else if (ext == ".h5" || ext == ".hdf5") {
        HDF5Reader reader(filepath.string(), hdf5_dataset);
        if (!reader.isRead()) {
            throw std::runtime_error("HDF5Reader failed to read metadata.");
        }
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_phase.define(result.ba, result.dm, 1, 1);
        amrex::iMultiFab mf_temp(result.ba, result.dm, 1, 0);
        reader.threshold(threshold_val, phase_active, phase_inactive, mf_temp);
        amrex::Copy(result.mf_phase, mf_temp, 0, 0, 1, 0);

    } else if (ext == ".raw") {
        int raw_w = 0;
        int raw_h = 0;
        int raw_d = 0;
        std::string raw_dtype_str = "UINT8";
        {
            amrex::ParmParse pp_raw("raw");
            pp_raw.query("width", raw_w);
            pp_raw.query("height", raw_h);
            pp_raw.query("depth", raw_d);
            pp_raw.query("datatype", raw_dtype_str);

            amrex::ParmParse pp_root;
            if (raw_w <= 0)
                pp_root.query("width", raw_w);
            if (raw_h <= 0)
                pp_root.query("height", raw_h);
            if (raw_d <= 0)
                pp_root.query("depth", raw_d);
            pp_root.query("datatype", raw_dtype_str);
        }
        if (raw_w <= 0 || raw_h <= 0 || raw_d <= 0) {
            throw std::runtime_error(
                "RAW format requires positive raw.width, raw.height, and raw.depth in inputs.");
        }
        const RawDataType raw_dt = RawReader::parseDataType(raw_dtype_str);
        if (raw_dt == RawDataType::UNKNOWN) {
            throw std::runtime_error("Unsupported raw.datatype: '" + raw_dtype_str + "'.");
        }
        RawReader reader(filepath.string(), raw_w, raw_h, raw_d, raw_dt);
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_phase.define(result.ba, result.dm, 1, 1);
        amrex::iMultiFab mf_temp(result.ba, result.dm, 1, 0);
        reader.threshold(threshold_val, phase_active, phase_inactive, mf_temp);
        amrex::Copy(result.mf_phase, mf_temp, 0, 0, 1, 0);

    } else {
        throw std::runtime_error("Unsupported file extension: " + ext +
                                 ". Supported: .tif, .tiff, .dat, .h5, .hdf5, .raw");
    }

    // Set up periodic geometry
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                      {AMREX_D_DECL(amrex::Real(result.domain_box.length(0)),
                                    amrex::Real(result.domain_box.length(1)),
                                    amrex::Real(result.domain_box.length(2)))});
    amrex::Array<int, AMREX_SPACEDIM> is_periodic = {AMREX_D_DECL(1, 1, 1)};
    result.geom.define(result.domain_box, &rb, 0, is_periodic.data());
    result.mf_phase.FillBoundary(result.geom.periodicity());

    return result;
}

GreyscaleImageData loadGreyscaleImage(const std::filesystem::path& filepath,
                                      const std::string& hdf5_dataset, int box_size,
                                      amrex::Real u_phase0, amrex::Real u_phase1, int verbose) {
    GreyscaleImageData result;
    if (!std::filesystem::exists(filepath)) {
        throw std::runtime_error("Input file does not exist: " + filepath.string());
    }
    if (verbose >= 1 && amrex::ParallelDescriptor::IOProcessor()) {
        amrex::Print() << "Reading greyscale image data from: " << filepath.string() << std::endl;
    }

    std::string ext;
    if (filepath.has_extension()) {
        ext = filepath.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    } else {
        throw std::runtime_error("File has no extension: " + filepath.string());
    }

    double default_scale = 1.0;
    if (ext == ".tif" || ext == ".tiff") {
        TiffReader reader(filepath.string());
        if (!reader.isRead()) {
            throw std::runtime_error("TiffReader failed to read metadata.");
        }
        if (reader.sampleFormat() == SAMPLEFORMAT_UINT) {
            if (reader.bitsPerSample() == 8) {
                default_scale = 255.0;
            } else if (reader.bitsPerSample() == 16) {
                default_scale = 65535.0;
            }
        } else if (reader.sampleFormat() == SAMPLEFORMAT_INT) {
            if (reader.bitsPerSample() == 8) {
                default_scale = 127.0;
            } else if (reader.bitsPerSample() == 16) {
                default_scale = 32767.0;
            }
        }
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_u.define(result.ba, result.dm, 1, 0);
        reader.readGreyscale(result.mf_u, u_phase0, u_phase1);
    } else if (ext == ".h5" || ext == ".hdf5") {
        HDF5Reader reader(filepath.string(), hdf5_dataset);
        if (!reader.isRead()) {
            throw std::runtime_error("HDF5Reader failed to read metadata.");
        }
        const H5::DataType nt = reader.getNativeDataType();
        if (nt == H5::PredType::NATIVE_UINT8) {
            default_scale = 255.0;
        } else if (nt == H5::PredType::NATIVE_INT8) {
            default_scale = 127.0;
        } else if (nt == H5::PredType::NATIVE_UINT16) {
            default_scale = 65535.0;
        } else if (nt == H5::PredType::NATIVE_INT16) {
            default_scale = 32767.0;
        }
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_u.define(result.ba, result.dm, 1, 0);
        reader.readGreyscale(result.mf_u, u_phase0, u_phase1);
    } else if (ext == ".raw") {
        int raw_w = 0, raw_h = 0, raw_d = 0;
        std::string raw_dtype_str = "UINT8";
        {
            amrex::ParmParse pp_raw("raw");
            pp_raw.query("width", raw_w);
            pp_raw.query("height", raw_h);
            pp_raw.query("depth", raw_d);
            pp_raw.query("datatype", raw_dtype_str);
            amrex::ParmParse pp_root;
            if (raw_w <= 0)
                pp_root.query("width", raw_w);
            if (raw_h <= 0)
                pp_root.query("height", raw_h);
            if (raw_d <= 0)
                pp_root.query("depth", raw_d);
            pp_root.query("datatype", raw_dtype_str);
        }
        if (raw_w <= 0 || raw_h <= 0 || raw_d <= 0) {
            throw std::runtime_error(
                "RAW format requires positive raw.width, raw.height, and raw.depth in inputs.");
        }
        const RawDataType raw_dt = RawReader::parseDataType(raw_dtype_str);
        if (raw_dt == RawDataType::UNKNOWN) {
            throw std::runtime_error("Unsupported raw.datatype: '" + raw_dtype_str + "'.");
        }
        if (raw_dt == RawDataType::UINT8) {
            default_scale = 255.0;
        } else if (raw_dt == RawDataType::INT8) {
            default_scale = 127.0;
        } else if (raw_dt == RawDataType::UINT16_LE || raw_dt == RawDataType::UINT16_BE) {
            default_scale = 65535.0;
        } else if (raw_dt == RawDataType::INT16_LE || raw_dt == RawDataType::INT16_BE) {
            default_scale = 32767.0;
        }
        RawReader reader(filepath.string(), raw_w, raw_h, raw_d, raw_dt);
        result.domain_box = reader.box();
        result.ba.define(result.domain_box);
        result.ba.maxSize(box_size);
        result.dm.define(result.ba);
        result.mf_u.define(result.ba, result.dm, 1, 0);
        reader.readGreyscale(result.mf_u, u_phase0, u_phase1);
    } else {
        throw std::runtime_error("Unsupported greyscale file extension: " + ext +
                                 ". Supported: .tif, .tiff, .h5, .hdf5, .raw");
    }

    const bool explicit_anchors = (std::abs(u_phase1 - u_phase0) > 0.0);
    result.raw_base = explicit_anchors ? static_cast<double>(u_phase0) : 0.0;
    result.raw_inv_span =
        explicit_anchors ? (1.0 / static_cast<double>(u_phase1 - u_phase0)) : (1.0 / default_scale);

    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)},
                      {AMREX_D_DECL(amrex::Real(result.domain_box.length(0)),
                                    amrex::Real(result.domain_box.length(1)),
                                    amrex::Real(result.domain_box.length(2)))});
    amrex::Array<int, AMREX_SPACEDIM> is_periodic = {AMREX_D_DECL(0, 0, 0)};
    result.geom.define(result.domain_box, &rb, 0, is_periodic.data());
    return result;
}

} // namespace OpenImpala

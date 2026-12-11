//! Cortical bone mapping, refinement and profile fits.

use ::cortical_bone_mapping as cbm;
use cbm::model::Params;
use numpy::ndarray::{Array2, ArrayView3};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::convert::*;
use crate::options::*;

pub(crate) fn result_dict<'py>(py: Python<'py>, r: &cbm::CbmResult) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("points", v3_array(py, &r.points))?;
    d.set_item("normals", v3_array(py, &r.normals))?;
    d.set_item("faces", faces_array(py, &r.faces))?;
    d.set_item("params", params_array(py, &r.params))?;
    d.set_item("residual", r.residual.clone().into_pyarray(py))?;
    d.set_item("vertex_ids", r.vertex_ids.clone().into_pyarray(py))?;
    d.set_item("surface_vertices", v3_array(py, &r.surface.vertices))?;
    d.set_item("surface_faces", faces_array(py, &r.surface.faces))?;
    d.set_item("global_params", r.global_params.to_vec())?;
    d.set_item("psf", r.psf.map(|p| p.to_vec()))?;
    d.set_item("rho_c", r.rho_c)?;
    if let Some(v) = &r.rho_c_node {
        d.set_item("rho_c_node", v.clone().into_pyarray(py))?;
    }
    let info = PyDict::new(py);
    info.set_item("method", &r.info.method)?;
    info.set_item("converged", r.info.converged)?;
    info.set_item("iterations", r.info.iterations)?;
    info.set_item("cg_iterations", r.info.cg_iterations)?;
    info.set_item("cost", r.info.cost)?;
    info.set_item("data_cost", r.info.data_cost)?;
    info.set_item("smoothing_cost", r.info.smoothing_cost)?;
    info.set_item("curvature_cost", r.info.curvature_cost)?;
    info.set_item("budget_exhausted", r.info.budget_exhausted)?;
    if let Some(s) = &r.info.spectral {
        info.set_item("spectral", spectral_dict(py, s)?)?;
    }
    let t = PyDict::new(py);
    for (k, v) in &r.info.timings {
        t.set_item(k, v)?;
    }
    info.set_item("timings", t)?;
    d.set_item("info", info)?;
    if let Some(v) = &r.volumetric {
        let vd = PyDict::new(py);
        vd.set_item("sigma_xy", v.sigma_xy)?;
        vd.set_item("sigma_z", v.sigma_z)?;
        vd.set_item("scanner_axis", v.scanner_axis)?;
        vd.set_item("voxels", v.voxels)?;
        vd.set_item("noise_sd", v.noise_sd)?;
        vd.set_item("noise_correlation", v.noise_correlation.to_vec())?;
        vd.set_item("noise_factor", v.noise_factor)?;
        vd.set_item("std_error_t", v.std_error_t.clone().into_pyarray(py))?;
        let share = Array2::from_shape_fn((v.data_share.len(), 4), |(i, j)| v.data_share[i][j]);
        vd.set_item("data_share", share.into_pyarray(py))?;
        vd.set_item("misfit", v.misfit.clone().into_pyarray(py))?;
        let reach: Vec<f64> = v.reach.iter().flat_map(|r| r.iter().copied()).collect();
        vd.set_item(
            "reach",
            Array2::from_shape_vec((v.reach.len(), 2), reach)
                .unwrap()
                .into_pyarray(py),
        )?;
        d.set_item("volumetric", vd)?;
    }
    if let Some((x, prof)) = &r.profiles {
        d.set_item("profile_x", x.clone().into_pyarray(py))?;
        let a = Array2::from_shape_vec((prof.n, prof.m), prof.values.clone()).unwrap();
        d.set_item("profiles", a.into_pyarray(py))?;
    }
    Ok(d)
}

/// Run cortical bone mapping; returns a dict of arrays.
#[pyfunction]
#[pyo3(signature = (image, mask, sub_mask, options))]
pub(crate) fn run<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    mask: PyReadonlyArray3<'py, u8>,
    sub_mask: Option<PyReadonlyArray3<'py, u8>>,
    options: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyDict>> {
    crate::logs::refresh();
    let opts = parse_options(options)?;
    let m = mask.as_array();
    let s: Option<ArrayView3<'_, u8>> = sub_mask.as_ref().map(|s| s.as_array());
    let res = with_image!(image, |img| py.detach(|| cbm::run(img, m, s, &opts)).map_err(to_pyerr))?;
    result_dict(py, &res)
}

/// Vertices, faces and cap flags of a surface.
type SurfaceArrays<'py> = (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<u32>>, Vec<bool>);

/// The smoothed surface of a mask, as the pipeline extracts it: vertices,
/// faces, and whether each vertex lies on a cap cut by the image edge.
#[pyfunction]
#[pyo3(signature = (mask, options))]
pub(crate) fn mask_surface<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray3<'py, u8>,
    options: &Bound<'py, PyDict>,
) -> PyResult<SurfaceArrays<'py>> {
    crate::logs::refresh();
    let opts = parse_options(options)?;
    let m = mask.as_array();
    let (mesh, border) = py.detach(|| cbm::pipeline::prepare_surface(&m, &opts));
    Ok((v3_array(py, &mesh.vertices), faces_array(py, &mesh.faces), border))
}

/// Refine a segmentation; returns a dict of arrays.
#[pyfunction]
#[pyo3(signature = (image, mask, sub_mask, options, refine, exclude=None))]
pub(crate) fn refine<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    mask: PyReadonlyArray3<'py, u8>,
    sub_mask: Option<PyReadonlyArray3<'py, u8>>,
    options: &Bound<'py, PyDict>,
    refine: &Bound<'py, PyDict>,
    exclude: Option<PyReadonlyArray3<'py, u8>>,
) -> PyResult<Bound<'py, PyDict>> {
    crate::logs::refresh();
    let opts = parse_options(options)?;
    let ro = parse_refine(refine)?;
    let m = mask.as_array();
    let s: Option<ArrayView3<'_, u8>> = sub_mask.as_ref().map(|s| s.as_array());
    let e: Option<ArrayView3<'_, u8>> = exclude.as_ref().map(|e| e.as_array());
    let r = with_image!(image, |img| py
        .detach(|| cbm::refine_segmentation_excluding(img, m, s, e, &opts, &ro))
        .map_err(to_pyerr))?;
    let d = PyDict::new(py);
    d.set_item("result", result_dict(py, &r.result)?)?;
    d.set_item("endosteal_vertices", v3_array(py, &r.endosteal.vertices))?;
    d.set_item("periosteal_mask", r.periosteal_mask.map(|m| m.into_pyarray(py)))?;
    d.set_item("endosteal_mask", r.endosteal_mask.map(|m| m.into_pyarray(py)))?;
    d.set_item("cortical_mask", r.cortical_mask.map(|m| m.into_pyarray(py)))?;
    d.set_item("history", history_list(py, &r.history)?)?;
    let surfs = PyList::empty(py);
    let sfaces = PyList::empty(py);
    for s in &r.surfaces {
        surfs.append(v3_array(py, &s.vertices))?;
        sfaces.append(faces_array(py, &s.faces))?;
    }
    d.set_item("surfaces", surfs)?;
    d.set_item("surfaces_faces", sfaces)?;
    d.set_item("converged", r.converged)?;
    d.set_item("stalled", r.stalled)?;
    d.set_item("message", &r.message)?;
    d.set_item("timings", r.timings.clone())?;
    let scanner = PyList::empty(py);
    for s in &r.scanner {
        let e = PyDict::new(py);
        e.set_item("psf", s.psf.map(|p| p.to_vec()))?;
        e.set_item("sigma", s.sigma)?;
        e.set_item("rho_c", s.rho_c)?;
        scanner.append(e)?;
    }
    d.set_item("scanner", scanner)?;
    Ok(d)
}

/// The spectral model's estimates as a dict.
fn spectral_dict<'py>(py: Python<'py>, s: &cbm::SpectralInfo) -> PyResult<Bound<'py, PyDict>> {
    let sd = PyDict::new(py);
    sd.set_item("per_node", s.per_node)?;
    sd.set_item("noise_sd", s.noise_sd)?;
    sd.set_item("noise_correlation", s.noise_correlation)?;
    sd.set_item("noise_length", s.noise_length)?;
    sd.set_item("texture_fraction", s.texture_fraction)?;
    sd.set_item("texture_period", s.texture_period)?;
    sd.set_item("texture_regularity", s.texture_regularity)?;
    sd.set_item("texture_length", s.texture_length)?;
    sd.set_item("texture_sd", s.texture_sd)?;
    sd.set_item("texture_cortex", s.texture_cortex)?;
    sd.set_item("pore_fraction", s.pore_fraction)?;
    sd.set_item("pore_length", s.pore_length)?;
    sd.set_item("pore_depth", s.pore_depth)?;
    Ok(sd)
}

/// A refinement's per-fit statistics as a list of dicts.
fn history_list<'py>(py: Python<'py>, history: &[cbm::IterationStats]) -> PyResult<Bound<'py, PyList>> {
    let hist = PyList::empty(py);
    for h in history {
        let e = PyDict::new(py);
        e.set_item("rms_displacement", h.rms_displacement)?;
        e.set_item("max_displacement", h.max_displacement)?;
        e.set_item("mean_thickness", h.mean_thickness)?;
        e.set_item("mean_residual", h.mean_residual)?;
        e.set_item("nodes", h.nodes)?;
        e.set_item("moving_nodes", h.moving_nodes)?;
        e.set_item("full_fit", h.full_fit)?;
        e.set_item("fit_converged", h.fit_converged)?;
        e.set_item("untrusted", h.untrusted)?;
        e.set_item("max_regional_rms", h.max_regional_rms)?;
        e.set_item("fit_iterations", h.fit_iterations)?;
        e.set_item("elapsed", h.elapsed)?;
        e.set_item("flipped_voxels", h.flipped_voxels)?;
        e.set_item("mask_change", h.mask_change)?;
        e.set_item("still_moving", h.still_moving)?;
        e.set_item("extrapolated", h.extrapolated)?;
        if let Some(s) = &h.spectral {
            e.set_item("spectral", spectral_dict(py, s)?)?;
        }
        hist.append(e)?;
    }
    Ok(hist)
}

/// Fit the profile model independently to each row of `profiles` (N × M)
/// sampled at `x` (M). Returns (params (N,5), cost (N,), iterations (N,),
/// converged (N,)).
#[pyfunction]
#[pyo3(signature = (profiles, x, init, rho_c, residual_boost, lower, upper, free, max_iterations, ftol, gtol, xtol))]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn fit_profiles<'py>(
    py: Python<'py>,
    profiles: PyReadonlyArray2<'py, f32>,
    x: Vec<f64>,
    init: PyReadonlyArray2<'py, f64>,
    rho_c: f64,
    residual_boost: f64,
    lower: Params,
    upper: Params,
    free: [bool; 5],
    max_iterations: usize,
    ftol: f64,
    gtol: f64,
    xtol: f64,
) -> PyResult<(
    Bound<'py, PyArray2<f64>>,
    Bound<'py, numpy::PyArray1<f64>>,
    Bound<'py, numpy::PyArray1<u32>>,
    Bound<'py, numpy::PyArray1<bool>>,
)> {
    crate::logs::refresh();
    let p = profiles.as_array();
    let (n, m) = p.dim();
    if m != x.len() {
        return Err(PyValueError::new_err("profiles must have one column per x"));
    }
    let ia = init.as_array();
    if ia.ncols() != 5 || (ia.nrows() != 1 && ia.nrows() != n) {
        return Err(PyValueError::new_err("init must be (5,) or (N, 5)"));
    }
    let inits: Vec<Params> = ia.rows().into_iter().map(|r| [r[0], r[1], r[2], r[3], r[4]]).collect();
    let values: Vec<f32> = p.iter().copied().collect();
    let prof = cbm::fit::profiles::Profiles {
        n,
        m,
        values,
        used: None,
    };
    let w = cbm::model::residual_weights(&x, residual_boost);
    let settings = cbm::fit::local::FitSettings {
        lower,
        upper,
        free,
        max_iterations,
        ftol,
        gtol,
        xtol,
    };
    let fits = py.detach(|| cbm::fit::local::fit_all(&prof, &x, &w, rho_c, &inits, &settings));
    let params: Vec<Params> = fits.iter().map(|f| f.params).collect();
    Ok((
        params_array(py, &params),
        fits.iter().map(|f| f.cost).collect::<Vec<_>>().into_pyarray(py),
        fits.iter().map(|f| f.iterations).collect::<Vec<_>>().into_pyarray(py),
        fits.iter()
            .map(|f| f.status.converged())
            .collect::<Vec<_>>()
            .into_pyarray(py),
    ))
}

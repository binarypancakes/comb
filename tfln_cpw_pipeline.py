"""
TFLN CPW traveling-wave electrode pipeline for HFSS 2026 R1 via PyAEDT.

Workflow:
  1. build_model()   - parametric GSG CPW on x-cut TFLN stack
  2. setup_solve()   - driven terminal setup, interpolating sweep, mesh seeding
  3. extract_rf()    - S-params, gamma -> (n_m, alpha), Zc
  4. export_fields() - cross-sectional E-field on a Cartesian grid
  5. compute_vpi()   - load .fld, normalize to per-volt, EO overlap -> Vpi*L

Requires: pip install pyaedt   (namespace: ansys.aedt.core)
"""

from dataclasses import dataclass, field
import numpy as np
from ansys.aedt.core import Hfss


# ----------------------------------------------------------------------
# 1. Parameters
# ----------------------------------------------------------------------
@dataclass
class CPWParams:
    # electrodes (um)
    w_signal: float = 15.0        # signal width
    gap: float = 5.0              # signal-to-ground gap
    w_ground: float = 100.0       # ground width (truncated)
    t_metal: float = 1.0          # electrode thickness
    # stack (um)
    t_clad: float = 1.0           # SiO2 cladding above LN (also buffer under metal)
    t_ln: float = 0.6             # LN film (model as unetched slab for RF)
    t_box: float = 4.7            # buried oxide
    t_sub: float = 50.0           # Si substrate (truncated, not full wafer)
    t_air: float = 30.0           # air above electrodes
    # length (um) -- keep SHORT; extract per-unit-length quantities
    length: float = 500.0
    # solve
    f_adapt: str = "50GHz"
    f_start: float = 1.0          # GHz
    f_stop: float = 110.0         # GHz
    n_freq: int = 401
    max_passes: int = 18
    max_delta_s: float = 0.005
    cores: int = 8
    # mesh seeding in the critical region (um)
    mesh_len_gap: float = 0.5     # in-plane seed in gap refinement boxes
    # LN clamped permittivity (Weis & Gaylord): eps11_S = 44.3, eps33_S = 27.9
    # x-cut, crystal Z in-plane along model X (across the gap):
    eps_ln: tuple = (27.9, 44.3, 44.3)   # (model x, y, z)
    tan_d_ln: float = 0.004
    eps_sio2: float = 3.9
    tan_d_sio2: float = 0.0004

    @property
    def y0_ln(self):   # bottom of LN film
        return self.t_box
    @property
    def y0_clad(self):
        return self.t_box + self.t_ln
    @property
    def y0_metal(self):
        return self.y0_clad + self.t_clad


# ----------------------------------------------------------------------
# 2. Geometry + materials
# ----------------------------------------------------------------------
def build_model(hfss: Hfss, p: CPWParams):
    m = hfss.modeler
    m.model_units = "um"

    # --- materials --------------------------------------------------
    ln = hfss.materials.add_material("LN_xcut")
    ln.permittivity = list(p.eps_ln)              # anisotropic
    ln.dielectric_loss_tangent = p.tan_d_ln

    sio2 = hfss.materials.add_material("SiO2_thermal")
    sio2.permittivity = p.eps_sio2
    sio2.dielectric_loss_tangent = p.tan_d_sio2

    # transverse extent: grounds + margin
    x_half = p.w_signal / 2 + p.gap + p.w_ground
    L = p.length

    # --- dielectric stack (y = vertical, z = propagation) -----------
    m.create_box([-x_half, 0, 0],            [2*x_half, p.t_box, L],
                 name="BOX",  material="SiO2_thermal")
    m.create_box([-x_half, p.y0_ln, 0],      [2*x_half, p.t_ln, L],
                 name="LN_film", material="LN_xcut")
    m.create_box([-x_half, p.y0_clad, 0],    [2*x_half, p.t_clad, L],
                 name="Cladding", material="SiO2_thermal")
    m.create_box([-x_half, -p.t_sub, 0],     [2*x_half, p.t_sub, L],
                 name="Substrate", material="silicon")
    m.create_box([-x_half, p.y0_metal, 0],   [2*x_half, p.t_air, L],
                 name="AirTop", material="vacuum")

    # --- GSG electrodes ---------------------------------------------
    y0, t = p.y0_metal, p.t_metal
    m.create_box([-p.w_signal/2, y0, 0], [p.w_signal, t, L],
                 name="Signal", material="gold")
    m.create_box([p.w_signal/2 + p.gap, y0, 0], [p.w_ground, t, L],
                 name="GndR", material="gold")
    m.create_box([-p.w_signal/2 - p.gap - p.w_ground, y0, 0], [p.w_ground, t, L],
                 name="GndL", material="gold")
    # Metal loss: at 50 GHz the skin depth in Au (~0.35 um) is comparable
    # to t_metal, so keep solve-inside ON for the signal electrode.
    for name in ["Signal", "GndR", "GndL"]:
        hfss.modeler[name].solve_inside = True

    # --- mesh refinement boxes in the gaps (the region that matters) ---
    # Dummy vacuum boxes spanning gap width x (film + cladding) height x full L.
    for side, x0 in (("R", p.w_signal/2), ("L", -p.w_signal/2 - p.gap)):
        m.create_box([x0, p.y0_ln, 0], [p.gap, p.t_ln + p.t_clad, L],
                     name=f"MeshBox{side}", material="vacuum")
        hfss.modeler[f"MeshBox{side}"].model = False  # non-model object

    hfss.mesh.assign_length_mesh(
        assignment=["MeshBoxR", "MeshBoxL"],
        inside_selection=True,
        maximum_length=f"{p.mesh_len_gap}um",
        maximum_elements=None,
        name="GapSeed",
    )
    # Seed the LN film itself so the vertical field gradient in the 600 nm
    # film is resolved (>= 3 elements through thickness):
    hfss.mesh.assign_length_mesh(
        assignment=["LN_film"],
        inside_selection=True,
        maximum_length=f"{p.t_ln/3:.3f}um",
        name="FilmSeed",
    )

    # --- wave ports at z=0 and z=L -----------------------------------
    # Port sheet sizing (quasi-static CPW rules of thumb):
    #   width  ~ 3-4x (w_signal + 2*gap), height ~ 4x gap, extending into
    #   substrate and air. Too-small ports distort Zc and gamma.
    pw = 4 * (p.w_signal + 2 * p.gap)
    ph_dn = min(p.t_sub + p.t_box, 4 * p.gap + p.t_box)
    ph_up = 4 * p.gap
    for zpos, pname in ((0, "P1"), (L, "P2")):
        sheet = m.create_rectangle(
            orientation="XY" if False else "Z",  # sheet normal along z
            origin=[-pw/2, p.y0_metal - ph_dn, zpos],
            sizes=[pw, ph_dn + ph_up + p.t_metal],
            name=f"{pname}_sheet",
        )
        hfss.wave_port(
            assignment=sheet,
            reference=["GndL", "GndR"],   # terminal refs (Driven Terminal)
            name=pname,
            renormalize=False,            # keep un-renormalized gamma/Zc
        )
    return hfss


# ----------------------------------------------------------------------
# 3. Setup + solve
# ----------------------------------------------------------------------
def setup_solve(hfss: Hfss, p: CPWParams):
    setup = hfss.create_setup(
        "Setup1",
        Frequency=p.f_adapt,
        MaximumPasses=p.max_passes,
        MaxDeltaS=p.max_delta_s,
        MinimumConvergedPasses=2,
    )
    setup.create_frequency_sweep(
        unit="GHz",
        name="Sweep1",
        start_frequency=p.f_start,
        stop_frequency=p.f_stop,
        num_of_freq_points=p.n_freq,
        sweep_type="Interpolating",
        save_fields=False,
    )
    hfss.analyze(cores=p.cores)
    return setup


# ----------------------------------------------------------------------
# 4. RF extraction: n_m(f), alpha(f), Zc(f)
# ----------------------------------------------------------------------
def extract_rf(hfss: Hfss, p: CPWParams, sweep="Setup1 : Sweep1"):
    c0 = 299792458.0
    out = {}

    # Port-mode propagation constant (2D eigen-solution at the port):
    # cleanest per-unit-length numbers for a uniform CPW.
    sol = hfss.post.get_solution_data(
        expressions=["re(Gamma(P1))", "im(Gamma(P1))"],
        setup_sweep_name=sweep,
    )
    f = np.asarray(sol.primary_sweep_values, float) * 1e9   # Hz
    alpha = np.asarray(sol.data_real("re(Gamma(P1))"))      # Np/m
    beta = np.asarray(sol.data_real("im(Gamma(P1))"))       # rad/m
    out["f"] = f
    out["n_m"] = beta * c0 / (2 * np.pi * f)
    out["alpha_dB_cm"] = alpha * 8.686 / 100.0

    # Characteristic impedance at the port:
    zsol = hfss.post.get_solution_data(
        expressions=["re(Zo(P1))", "im(Zo(P1))"],
        setup_sweep_name=sweep,
    )
    out["Zc"] = (np.asarray(zsol.data_real("re(Zo(P1))"))
                 + 1j * np.asarray(zsol.data_real("im(Zo(P1))")))

    # Full S-params (includes 3D effects, use for sanity/de-embed checks):
    hfss.export_touchstone(output_file=str(hfss.working_directory) + "/cpw.s2p")
    return out


# ----------------------------------------------------------------------
# 5. Field export: cross-section grid at z = L/2
# ----------------------------------------------------------------------
def export_fields(hfss: Hfss, p: CPWParams, freq_ghz=1.0,
                  dx=0.05, dy=0.05, setup="Setup1 : LastAdaptive"):
    """Export E on a Cartesian grid over the region that matters for the
    overlap: gaps + signal edge, film + cladding. Export at phase 0 and 90
    to reconstruct the complex field."""
    x0 = -(p.w_signal/2 + p.gap + 2.0)
    x1 = +(p.w_signal/2 + p.gap + 2.0)
    y0 = p.y0_ln - 0.5
    y1 = p.y0_metal + 0.5
    zc = p.length / 2
    files = {}
    for ph in (0, 90):
        fpath = f"{hfss.working_directory}/E_xsec_ph{ph}.fld"
        hfss.post.export_field_file(
            quantity="E",
            solution=setup,
            variations={"Freq": f"{freq_ghz}GHz", "Phase": f"{ph}deg"},
            output_file=fpath,
            grid_type="Cartesian",
            grid_start=[x0, y0, zc],
            grid_stop=[x1, y1, zc],
            grid_step=[dx, dy, 0],
        )
        files[ph] = fpath
    return files


# ----------------------------------------------------------------------
# 6. Post-processing: normalization + EO overlap  (pure numpy, no AEDT)
# ----------------------------------------------------------------------
def load_fld(path):
    """Parse HFSS .fld grid export: rows of x y z Ex Ey Ez (skip header)."""
    data = np.loadtxt(path, skiprows=2)
    x, y = data[:, 0], data[:, 1]
    E = data[:, 3:6]
    xu, yu = np.unique(x), np.unique(y)
    shape = (yu.size, xu.size)
    # rows are ordered x-fastest in AEDT grid exports; reshape accordingly
    Ex = E[:, 0].reshape(shape)
    Ey = E[:, 1].reshape(shape)
    Ez = E[:, 2].reshape(shape)
    return xu, yu, Ex, Ey, Ez


def compute_vpi(files, p: CPWParams, opt_mode, wavelength=1.55e-6,
                n_e=2.138, r33=30.8e-12):
    """
    files    : dict {0: path, 90: path} from export_fields
    opt_mode : dict with 'x','y' (um grids) and 'I' = |E_opt|^2 for ONE arm,
               e.g. imported from Lumerical MODE.
    Returns Vpi*L (V*cm) for push-pull, plus the per-volt field map.
    """
    xu, yu, Ex0, _, _ = load_fld(files[0])
    _, _, Ex90, _, _ = load_fld(files[90])
    Ex = Ex0 + 1j * Ex90                       # complex phasor, V/m

    # --- normalize to per-volt ---------------------------------------
    # HFSS wave ports are power-normalized (1 W incident). Recover the gap
    # voltage at this z-plane by integrating Ex across the gap at film
    # mid-height, then scale. This removes any ambiguity about the drive.
    y_mid = p.y0_ln + p.t_ln / 2
    iy = np.argmin(np.abs(yu - y_mid))
    ix_gap = (xu >= p.w_signal/2) & (xu <= p.w_signal/2 + p.gap)
    V_gap = np.trapz(Ex[iy, ix_gap], xu[ix_gap] * 1e-6)   # volts (complex)
    Ex_per_volt = Ex / V_gap                               # (V/m)/V = 1/m

    # --- overlap on the optical mode grid -----------------------------
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator(
        (yu, xu), np.real(Ex_per_volt), bounds_error=False, fill_value=0.0)
    Xo, Yo = np.meshgrid(opt_mode["x"], opt_mode["y"])
    Erf = interp(np.stack([Yo.ravel(), Xo.ravel()], axis=-1)).reshape(Xo.shape)

    I = opt_mode["I"]
    Gamma = (p.gap * 1e-6) * np.trapz(np.trapz(Erf * I, opt_mode["x"]*1e-6),
                                      opt_mode["y"]*1e-6) \
            / np.trapz(np.trapz(I, opt_mode["x"]*1e-6), opt_mode["y"]*1e-6)

    # push-pull MZM, single-drive:
    VpiL = wavelength * (p.gap * 1e-6) / (2 * n_e**4 * r33 * Gamma)  # V*m
    return {"Gamma": Gamma, "VpiL_Vcm": VpiL * 100, "Ex_per_volt": Ex_per_volt,
            "grid": (xu, yu)}


# ----------------------------------------------------------------------
# 7. Driver
# ----------------------------------------------------------------------
def run(params: CPWParams, project="TFLN_CPW", non_graphical=True):
    hfss = Hfss(
        project=project,
        design=f"g{params.gap}_w{params.w_signal}",
        solution_type="Terminal",
        version="2026.1",
        non_graphical=non_graphical,
        new_desktop=True,
        close_on_exit=True,
    )
    try:
        build_model(hfss, params)
        setup_solve(hfss, params)
        rf = extract_rf(hfss, params)
        flds = export_fields(hfss, params)
    finally:
        hfss.save_project()
        hfss.release_desktop(close_projects=False, close_desktop=True)
    return rf, flds


if __name__ == "__main__":
    p = CPWParams(gap=5.0, w_signal=15.0)
    rf, flds = run(p)
    print(f"n_m @ 50 GHz ~ {np.interp(50e9, rf['f'], rf['n_m']):.3f}")
    print(f"alpha @ 50 GHz ~ {np.interp(50e9, rf['f'], rf['alpha_dB_cm']):.2f} dB/cm")

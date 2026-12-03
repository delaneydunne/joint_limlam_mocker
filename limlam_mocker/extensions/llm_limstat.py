import numpy as np
import astropy.units as u
import astropy.constants as const
from astropy.convolution import Gaussian2DKernel
# limstat imports
from limstat.simulations import foregrounds
from limstat.fast_interferometer import fast_interferometer


def get_CHORD_antennas():
    """
    function to generate a 2D array containing the positions of each 
    CHORD antenna
    output array will have dimensions (N_ants, 2), with E-W positions 
    in the [:,0]th index and N-S positions in the [:,1]th index
    it will carry astropy m units
    """
    csEW = 6.3*u.m
    csNS = 8.5*u.m
    celev = 545.671*u.m 
    
    xpos = np.linspace(0, (22-1)*csEW.value, num=22)
    ypos = np.linspace(0, (24-1)*csNS.value, num=24)
    # yrot -= np.min(yrot)
    
    xgrid, ygrid = np.meshgrid(xpos, ypos)
    cantpos_act = np.vstack((xgrid.flatten()[:], ygrid.flatten()[:])).T * u.m

    cantpos_act = np.delete(cantpos_act, np.s_[24*22-22], 0)
    cantpos_act = np.delete(cantpos_act, np.s_[22*(24-6)-12], 0)
    cantpos_act = np.delete(cantpos_act, np.s_[22*(24-17)-12], 0)
    cantpos_act = np.delete(cantpos_act, np.s_[22*(24-17)-2], 0)
    cantpos_act = np.delete(cantpos_act, np.s_[21:22*6:22], 0)
    cantpos_act = np.delete(cantpos_act, np.s_[20:22*6:21], 0)

    return cantpos_act

def gaussian_primary_beam(dish_diam, eta, params):
    """
    assuming that eventually I will want to use a better primary beam model, so making this
    modular enough to switch out
    """
    # give the dish diameter units (assume m) if it doesn't have them
    if not isinstance(dish_diam, u.Quantity): 
        dish_diam = dish_diam * u.m

    freqs = np.linspace(params.nu_i,params.nu_f,params.nmaps+1)[:-1]*u.GHz
    wavelengths = (const.c / freqs).to(u.m)
    # half-power beam width in degrees
    hpbw = (1.2 * wavelengths / dish_diam * u.rad).to(u.deg)
    # turn this into a gaussian standard deviation
    sigma_hpbw = hpbw / (2*np.sqrt(2*np.log(2)))
    # pixel units
    pix_size = params.fov_x / params.npix_x
    sigma_hpbw_pix = sigma_hpbw / pix_size

    # make a gaussian model in each channel
    pb_chans = []
    for sig in sigma_hpbw_pix:
        # get 2d kernel
        pb_chan = Gaussian2DKernel(sig.value, x_size=params.npix_x, y_size=params.npix_x).array
        # peak-normalize
        pb_chans.append(pb_chan / np.max(pb_chan))
    primary_beam = np.stack(pb_chans, axis=-1)

    return primary_beam


def observe_with_chord(mapinst, params, in_place=False):
    """
    take a signal map that's been generated with limlam_mocker and generate
    a CHORD dirty with it, using LIMstat
    parameters this requires:
    params.Tsys_chord: CHORD system temperature in K
    params.tobs_chord: CHORD observation time in hours
    params.add_chord_noise: bool, whether to add chord noise
    params.do_pbcor: whether to multiply in the primary beam
    params.pbcor_model: function name to call to get the primary beam
    params.aperture_efficiency: aperture efficiency for primary beam
    """

    # chord antenna positions
    chord_ants = get_CHORD_antennas()

    # set up instrument object
    instrument = fast_interferometer(
        ant_locs = chord_ants,
        theta_x = params.fov_x*u.deg,
        theta_y = params.fov_y*u.deg,
        x_npix = params.npix_x,
        y_npix = params.npix_y,
        T_sys = params.Tsys_chord*u.K, 
        t_obs = params.tobs_chord*u.h, 
        bandwidth = (params.nu_i - params.nu_f)/params.nmaps*u.GHz    
    )

    # generate the dirty cube array
    dirty_cube = instrument.get_dirty_cube(mapinst.map, 
                                           mapinst.nu_binedges[:-1]*u.GHz, 
                                           noise=params.add_chord_noise)

    # divide out the dirty beam peak normalization
    dirty_beam = instrument.get_psf(np.nanmean(mapinst.nu_binedges*u.GHz))
    beam_norm = np.nanmax(dirty_beam)
    dirty_cube = dirty_cube * beam_norm

    # correct for the primary beam
    if params.do_pbcor:
        print(f'multiplying in primary beam using {params.pbcor_model} model')
        if params.pbcor_model == 'gaussian_primary_beam':
            pbcor_model = gaussian_primary_beam
        else:
            print("Don't know that primary beam model")
        pbarr = pbcor_model(6*u.m, params.aperture_efficiency, params)
        dirty_cube *= pbarr

    # store arrays within a map object as appropriate
    if in_place:
        mapinst.sky_map = mapinst.map
        mapinst.map = dirty_cube
        mapinst.dirty_beam_norm = beam_norm
        return
    else:
        dirtymapinst = mapinst.copy()
        dirtymapinst.map = dirty_cube
        dirtymapinst.sky_map = mapinst.map
        dirtymapinst.dirty_beam_norm = beam_norm
        return dirtymapinst
    
import numpy as np
import astropy.units as u
import astropy.constants as const
from astropy.convolution import Gaussian2DKernel
from multiprocessing import Pool
from itertools import repeat
from mpi4py import MPI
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


def get_dirty_chan(i, objs):
    instr, maparr, freqarr, add_chord_noise = objs
    # worker function to be called from observe_with_chord
    dirty_chan = instr.get_dirty_map(maparr[:,:,i], 
                                     freqarr[i]*u.GHz,
                                     add_chord_noise)
    return dirty_chan


def observe_with_chord(mapinst, params, in_place=False, parallelize=True, 
                       nthreads=10):
    """
    take a signal map that's been generated with limlam_mocker and generate
    a CHORD dirty with it, using LIMstat
    -------
    inputs:
        mapinst: SimMap() object with the raw sky map in it
        params: SimParameters() object with metainfo
            parameters this requires:
            params.Tsys_chord: CHORD system temperature in K
            params.tobs_chord: CHORD observation time in hours
            params.add_chord_noise: bool, whether to add chord noise
            params.do_pbcor: whether to multiply in the primary beam
            params.pbcor_model: function name to call to get the primary beam
            params.aperture_efficiency: aperture efficiency for primary beam
        in_place: if true, will change the .map attr to be the dirty cube, and move the 
            input .map to .sky_map. if not, will generate a new SimMap instance with these
            attributes
        parallelize: if true, will parallelize over channels when making the dirty cube
        nthreads: the number of threads used for the dirty cube parallization
    -------
    returns:
        mapinst: SimMap() object with changed attributes:
            sky_map: input (ground truth) sky
            map: dirty cube
            dirty_beam_norm: the peak value of the generated dirty beam at the mean 
                input frequency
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

    if parallelize == True:
        # get dirty cube with parallelization (using nthreads parallel threads)
        print(f'Running in parallel using {nthreads} threads')
        
        with Pool(processes=nthreads) as pool:
            dirty_chans = pool.starmap(get_dirty_chan,
                                       zip(range(len(mapinst.nu_binedges[:-1])), 
                                           repeat((instrument, mapinst.map, mapinst.nu_binedges[:-1], params.add_chord_noise))))
        dirty_cube = np.stack(dirty_chans, axis=-1)

    else:
        # generate the dirty cube array linearly
        dirty_cube = instrument.get_dirty_cube(mapinst.map, 
                                            mapinst.nu_binedges[:-1]*u.GHz, 
                                            noise=params.add_chord_noise)

    # divide out the dirty beam peak normalization
    print('generating dirty beam')
    if parallelize:
        freqarr = mapinst.nu_binedges[:-1]*u.GHz
        with Pool(processes=nthreads) as pool:
            psf_chans = pool.map(instrument.get_psf, iter(freqarr))
    else:
        psf_chans = [instrument.get_psf(nu) for nu in mapinst.nu_binedges[:-1]*u.GHz]
    dirty_beam = np.stack(psf_chans, axis=-1)
    beam_norm = np.nanmax(dirty_beam, axis=(0,1))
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
    
def observe_with_chord_mpi(mapinst, params, in_place=False, parallelize=True):
    """
    Generate a CHORD dirty map from a LIMlam_mocker SimMap. Same as above,
    but parallizes with MPI instead of with python multiprocessing

    When parallelize=True, frequency channels are distributed across the
    ranks in MPI.COMM_WORLD. Run the calling script with, for example:

        mpirun -np 8 python test_run.py

    All ranks must call this function with the same mapinst and params.
    The completed map is assembled on rank 0 only; non-root ranks return
    None. When parallelize=False, the calculation is performed serially
    on the calling rank.

    Parameters
    ----------
    mapinst : SimMap
        Input sky map.
    params : SimParameters
        Must contain the CHORD and primary-beam parameters used below.
    in_place : bool
        If True, replace mapinst.map with the dirty cube on rank 0.
    parallelize : bool
        Distribute frequency channels across MPI ranks.

    Returns
    -------
    On rank 0, the modified map object (unless in_place=True, in which case
    None). On non-root ranks, None.
    """
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Each rank constructs its own instrument object. This avoids having to
    # pickle or communicate the instrument between MPI processes.
    chord_ants = get_CHORD_antennas()
    instrument = fast_interferometer(
        ant_locs=chord_ants,
        theta_x=params.fov_x*u.deg,
        theta_y=params.fov_y*u.deg,
        x_npix=params.npix_x,
        y_npix=params.npix_y,
        T_sys=params.Tsys_chord*u.K,
        t_obs=params.tobs_chord*u.h,
        bandwidth=(params.nu_i - params.nu_f)/params.nmaps*u.GHz
    )

    freqarr = mapinst.nu_binedges[:-1] * u.GHz
    nchan = len(freqarr)

    if parallelize:
        print(f'MPI rank {rank}/{size}: processing frequency channels')
        # Round-robin assignment balances the channel count across ranks.
        local_indices = np.arange(rank, nchan, size)
    else:
        # Serial execution on each caller; intended for a single MPI rank.
        local_indices = np.arange(nchan)

    # Calculate dirty-map and PSF channels on the same rank. The instrument
    # is local to this process, so no multiprocessing/pickling is needed.
    local_dirty = []
    local_psf = []
    for i in local_indices:
        local_dirty.append((
            int(i),
            instrument.get_dirty_map(
                mapinst.map[:, :, i],
                freqarr[i],
                params.add_chord_noise
            )
        ))
        local_psf.append((
            int(i),
            instrument.get_psf(freqarr[i])
        ))

    if parallelize:
        gathered_dirty = comm.gather(local_dirty, root=0)
        gathered_psf = comm.gather(local_psf, root=0)
        if rank != 0:
            return None
        dirty_by_channel = [item for rank_items in gathered_dirty
                            for item in rank_items]
        psf_by_channel = [item for rank_items in gathered_psf
                          for item in rank_items]
    else:
        dirty_by_channel = local_dirty
        psf_by_channel = local_psf

    # Only rank 0 reaches this point in MPI mode.
    dirty_by_channel.sort(key=lambda item: item[0])
    psf_by_channel.sort(key=lambda item: item[0])

    if len(dirty_by_channel) != nchan or len(psf_by_channel) != nchan:
        raise RuntimeError(
            'MPI channel gathering was incomplete: '
            f'got {len(dirty_by_channel)} dirty channels and '
            f'{len(psf_by_channel)} PSF channels; expected {nchan}.'
        )

    dirty_cube = np.stack([arr for _, arr in dirty_by_channel], axis=-1)
    dirty_beam = np.stack([arr for _, arr in psf_by_channel], axis=-1)

    # Preserve the original dirty-beam peak normalization.
    print('generating dirty beam')
    beam_norm = np.nanmax(dirty_beam, axis=(0, 1))
    dirty_cube = dirty_cube * beam_norm

    # Preserve the original primary-beam correction.
    if params.do_pbcor:
        print(f'multiplying in primary beam using {params.pbcor_model} model')
        if params.pbcor_model == 'gaussian_primary_beam':
            pbcor_model = gaussian_primary_beam
        else:
            raise ValueError(
                f"Unknown primary beam model: {params.pbcor_model}"
            )
        pbarr = pbcor_model(6*u.m, params.aperture_efficiency, params)
        dirty_cube *= pbarr

    # Store arrays within a map object as appropriate. In MPI mode this
    # section is executed only on rank 0.
    if in_place:
        mapinst.sky_map = mapinst.map
        mapinst.map = dirty_cube
        mapinst.dirty_beam_norm = beam_norm
        return None

    dirtymapinst = mapinst.copy()
    dirtymapinst.map = dirty_cube
    dirtymapinst.sky_map = mapinst.map
    dirtymapinst.dirty_beam_norm = beam_norm
    return dirtymapinst
        
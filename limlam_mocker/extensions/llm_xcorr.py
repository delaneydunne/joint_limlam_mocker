import numpy as np

"""
functions for performing cross-correlations
all from Dongwoo Chung (dongwooc@cornell.edu)
"""

def _ra_dec_nu_to_hitmap(ra,dec,nu,mapinst,weights=None):
    """
    bin an input halo catalog into a 3d histogram (a map)

    inputs:
    -------
        ra: (array-like of length nhalo)
            right ascension of the halos
        dec: (array-like of length nhalo)
            declination of the halos
        nu: (array-like of length nhalo)
            (observed) frequency of the halos
        mapinst: SimMap object
            used for getting the grid
        weights: (optional, array-like of length nhalo)
            if passed, will weight the histogram by these values (e.g. by luminosity)
    outputs:
    --------
        hitmap: (array-like of shape [epix_bineges_x, pix_binedges_y, nu_binedges])
            the resulting hit map
    """
    hitmaps, hitedges = np.histogramdd( np.c_[ra, dec, nu],
        bins = (mapinst.pix_binedges_x, mapinst.pix_binedges_y, 
                    mapinst.nu_binedges[::-1]), weights=weights )
    return hitmaps[:,:,::-1]

def _def_kspace_params(mapinst,redshift_to_chi,dk_scale=1,logscale=False,inputkbins=None):
    """
    define a grid of k-scales to perform the fft at

    inputs:
    -------
        mapinst: SimMap object
            the mock intensity map you will be transforming
        redshift_to_chi: function
            function for getting the comoving distance from redshift (assuming no curvature)
        dk_scale: int (optional, default=1)
            factor by which to scale up the steps between k bin edges (code
            assumes they should be incremented by the mapinst voxel size)
        logscale: bool (optional, defualt=False)
            if true, will logspace bins rather than linspace them
        kbins: arraylike of floats (optional, default=None)
            if passed, will bin power spectrum onto this array rather than an 
            automatically-generated one
    outputs:
    --------
    adds attributes to mapinst:
        voxcovol:
            (comoving) volume of a voxel
        totalcovol:
            (comoving) volume of the whole map
        k: array-like
            the k-bin CENTERS
        kbins: array-like
            the k-bin EDGES
        kgrid: 
            3d grid of k-bins
        Nmodes: array-like
            the number of fourier modes contributing to each kbin
        fftsq_to_Pk: 
            unit conversion to get to power spectrum
    """
    x,y,z = mapinst.pix_binedges_x, mapinst.pix_binedges_y, mapinst.nu_binedges
    # calculate the comoving distance to each frequency bin
    zco = redshift_to_chi(mapinst.nu_rest/z-1).value
    # assume comoving transverse distance = comoving distance
    #     (i.e. no curvature)
    avg_ctd = np.mean(zco) # average comoving distance
    # (relative) comoving transverse distance of each spaxel
    xco = x/(180)*np.pi*avg_ctd
    yco = y/(180)*np.pi*avg_ctd
    # mean width in cMpc of each voxel along each axis
    dxco, dyco, dzco = [np.abs(np.mean(np.diff(d))) for d in (xco, yco, zco)]
    # volume of a voxel in cMpc
    mapinst.voxcovol = dxco*dyco*dzco
    # volume of the whole map in cMpc
    mapinst.totalcovol = np.ptp(xco)*np.ptp(yco)*np.ptp(zco)
    # edges of each voxel in fourier space (k bins)
    kx = 2*np.pi*np.fft.fftfreq(xco.size-1,d=dxco)
    ky = 2*np.pi*np.fft.fftfreq(yco.size-1,d=dyco)
    kz = 2*np.pi*np.fft.rfftfreq(zco.size-1,d=dzco)
    mapinst.kvec = np.meshgrid(kx,ky,kz,indexing='ij')
    # spherically averaged k values for each voxel
    kgrid = np.sqrt(sum(ki**2 for ki in mapinst.kvec))
    # generated spacing between k bins for the final power spectrum 
    # (equal to the smallest distance between two voxels)
    dk = max(np.diff(kx)[0],np.diff(ky)[0],np.diff(kz)[0])*dk_scale
    # number of k bins
    kmax_dk = int(np.ceil(max(np.amax(kx),np.amax(ky),np.amax(kz))/dk))

    # define the k-values to bin the 1D power spectrum onto
    if np.any(inputkbins):
        # if bins are passed, just use those
        kbins = inputkbins
    else:
        # generate some bins
        if not logscale:
            # linear spacing
            kbins = np.linspace(0,kmax_dk*dk,kmax_dk+1) # bin EDGES
        else:
            # logarithmic spacing
            kbins = np.logspace(-1.39, np.log10(kmax_dk*dk),kmax_dk+1) # bin EDGES
    
    # number of fourier modes contributing to each bin
    Nmodes = np.histogram(kgrid[kgrid>0],bins=kbins)[0]
    
    # centers of each bin
    k = (kbins[1:]+kbins[:-1])/2

    # transformation between a given field's fourier transform and the resulting power spectrum
    # (just equal to Vvox^2/Vsurv)
    fftsq_to_Pk=(dxco*dyco*dzco)**2/np.abs(np.ptp(xco)*np.ptp(yco)*np.ptp(zco))

    # save quantities
    mapinst.k = k
    mapinst.kbins = kbins
    mapinst.kgrid = kgrid
    mapinst.Nmodes = Nmodes
    mapinst.fftsq_to_Pk = fftsq_to_Pk

def _def_kspace_params_2d(mapinst,redshift_to_chi,dk_scale=1,logscale=False,inputkbins=None):
    """
    define a grid of k-scales to perform the fft at, using cylindrical (2D) binning

    inputs:
    -------
        mapinst: SimMap object
            the mock intensity map you will be transforming
        redshift_to_chi: function
            function for getting the comoving distance from redshift (assuming no curvature)
        dk_scale: int (optional, default=1)
            factor by which to scale up the steps between k bin edges (code
            assumes they should be incremented by the mapinst voxel size)
        logscale: bool (optional, defualt=False)
            if true, will logspace bins rather than linspace them
        kbins: [kperp, kpar], arraylike of floats (optional, default=None)
            if passed, will bin power spectrum onto this array rather than an 
            automatically-generated one
    outputs:
    --------
    adds attributes to mapinst:
        voxcovol:
            (comoving) volume of a voxel
        totalcovol:
            (comoving) volume of the whole map
        k_2d: array-like
            the k-bin CENTERS
        kbins: array-like
            the k-bin EDGES
        kgrid: 
            3d grid of k-bins
        Nmodes: array-like
            the number of fourier modes contributing to each kbin
        fftsq_to_Pk: 
            unit conversion to get to power spectrum
    """
    x,y,z = mapinst.pix_binedges_x, mapinst.pix_binedges_y, mapinst.nu_binedges
    # calculate the comoving distance to each frequency bin
    zco = redshift_to_chi(mapinst.nu_rest/z-1).value
    # assume comoving transverse distance = comoving distance
    #     (i.e. no curvature)
    avg_ctd = np.mean(zco) # average comoving distance
    # (relative) comoving transverse distance of each spaxel
    xco = x/(180)*np.pi*avg_ctd
    yco = y/(180)*np.pi*avg_ctd
    # mean width in cMpc of each voxel along each axis
    dxco, dyco, dzco = [np.abs(np.mean(np.diff(d))) for d in (xco, yco, zco)]
    # volume of a voxel in cMpc
    mapinst.voxcovol = dxco*dyco*dzco
    # volume of the whole map in cMpc
    mapinst.totalcovol = np.ptp(xco)*np.ptp(yco)*np.ptp(zco)
    # edges of each voxel in fourier space (k bins)
    kx = 2*np.pi*np.fft.fftfreq(xco.size-1,d=dxco)
    ky = 2*np.pi*np.fft.fftfreq(yco.size-1,d=dyco)
    kz = 2*np.pi*np.fft.rfftfreq(zco.size-1,d=dzco)
    mapinst.kvec = np.meshgrid(kx,ky,kz,indexing='ij')
    # spherically averaged k values for each voxel
    kgrid = np.sqrt(sum(ki**2 for ki in mapinst.kvec))
    # generated spacing between k bins for the final power spectrum 
    # (equal to the smallest distance between two voxels), for each axis
    dklist = np.array([np.diff(kx)[0], np.diff(ky)[0], np.diff(kz)[0]]) * dk_scale
    # number of k bins for each axis
    kmax_dklist = (np.array([np.amax(kx), np.amax(ky), np.amax(kz)]) / dklist).astype(int)

    # cylindrical coordinate values
    kperp = np.sqrt(mapinst.kvec[0]**2 + mapinst.kvec[1]**2)
    kpar = mapinst.kvec[2]

    # define the k-values to bin the power spectrum onto
    if inputkbins is not None:
        # if bins are passed, just use those
        kbins_1d = inputkbins
    else:
        # generate some bins
        if not logscale:
            # linear spacing, bin EDGES
            kbins_1d = [np.linspace(0, kmax_dklist[0]*dklist[0], kmax_dklist[0]+1),
                        np.linspace(0, kmax_dklist[2]*dklist[2], kmax_dklist[2]+1)]
        else:
            # logarithmic spacing, bin EDGES
            # setting minimum kscale to the smallest spherical kvalue away from zero
            kbins_1d = [np.logspace(np.log10(dklist[0]), np.log10(kmax_dklist[0]*dklist[0]), kmax_dklist[0]+1),
                        np.logspace(np.log10(dklist[1]), np.log10(kmax_dklist[2]*dklist[2]), kmax_dklist[2]+1)]

    # number of fourier modes contributing to each bin
    Nmodes = np.histogram2d(kperp[kgrid>0],kpar[kgrid>0],bins=kbins_1d)[0].T

    # bin centers in 1d and 2d
    kcents_1d = [(kbins_1d[0][1:]+kbins_1d[0][:-1])/2,
                 (kbins_1d[1][1:]+kbins_1d[1][:-1])/2]
    
    # transformation between a given field's fourier transform and the resulting power spectrum
    # (just equal to Vvox^2/Vsurv)
    fftsq_to_Pk=(dxco*dyco*dzco)**2/np.abs(np.ptp(xco)*np.ptp(yco)*np.ptp(zco))

    # save quantities
    mapinst.kperpbe = kbins_1d[0]
    mapinst.kparbe = kbins_1d[1]
    mapinst.kperpbc = kcents_1d[0]
    mapinst.kparbc = kcents_1d[1]
    mapinst.kgrid_2d = [kperp, kpar]
    mapinst.kgrid_1d = kgrid
    mapinst.Nmodes = Nmodes
    mapinst.fftsq_to_Pk = fftsq_to_Pk

def halos_to_hitmap(halos,mapinst,weights=None):
    """
    wrapper function to generate hitmap directly from HaloCatalog object
    """
    return _ra_dec_nu_to_hitmap(halos.ra, halos.dec, halos.nucat, mapinst,
                                    weights=weights)
    
def map_to_xspec_arbitrary(mapinst, attr1, attr2, params, Pkvec=False, fluct=False, logscale=True):
    """
    cross-correlation between two arbitrary maps within a SimMap instance
    the two maps HAVE to be on the same cosmological grid (freq values will probably be different)
    basically the same as above just more intuitive to call
    """
    # get fourier bins, etc
    _def_kspace_params(mapinst, params.cosmo.comoving_distance, logscale=logscale)

    # get the two maps
    map1 = mapinst.__getattribute__(attr1)
    map2 = mapinst.__getattribute__(attr2)

    # get fluctuation maps from each if that's the goal
    if fluct == True:
        map1 = map1 / np.nanmean(map1) - 1
        map2 = map2 / np.nanmean(map2) - 1

    # get cross-power spectrum
    Pk_3D = mapinst.fftsq_to_Pk*np.real(np.fft.rfftn(map1)*np.conj(np.fft.rfftn(map2)))
    Pk_nmodes = np.histogram(mapinst.kgrid[mapinst.kgrid>0],
                             bins=mapinst.kbins,
                             weights=Pk_3D[mapinst.kgrid>0])[0]
    if hasattr(mapinst, 'Nmodes'):
        nmodes = mapinst.Nmodes
    else:
        nmodes = np.histogram(mapinst.kgrid[mapinst.kgrid>0],bins=mapinst.kbins)[0]
    Pk = Pk_nmodes/nmodes

    return mapinst.k, Pk, nmodes

def map_to_linespec(mapinst,Pkvec=False,attribute='map'):
    """
    auto-power spectrum using the passed attribute (defaults to map)
    """
    t = getattr(mapinst, attribute)
    Pk_3D = mapinst.fftsq_to_Pk*np.abs(np.fft.rfftn(t))**2
    k = mapinst.k
    kgrid = mapinst.kgrid
    kbins = mapinst.kbins
    Pk_nmodes = np.histogram(kgrid[kgrid>0],bins=kbins,weights=Pk_3D[kgrid>0])[0]
    if hasattr(mapinst,'Nmodes'):
        nmodes = mapinst.Nmodes
    else:
        nmodes = np.histogram(kgrid[kgrid>0],bins=kbins)[0]
    Pk = Pk_nmodes/nmodes
    
    if Pkvec:
        return k,Pk,nmodes,Pk_3D
    else:
        return k,Pk,nmodes
    
def map_to_xspec_arbitrary_2d(mapinst, attr1, attr2, params, fluct=False, 
                              logscale=True, dk_scale=1, inputkbins=None):
    """
    cross-correlation between two arbitrary maps within a SimMap instance
    using 2d (cylindrical binning)
    the two maps HAVE to be on the same cosmological grid (freq values will probably be different)
    basically the same as above just more intuitive to call
    """
    # get fourier bins, etc
    _def_kspace_params_2d(mapinst, params.cosmo.comoving_distance, logscale=logscale, 
                          dk_scale=dk_scale, inputkbins=inputkbins)

    # get the two maps
    map1 = mapinst.__getattribute__(attr1)
    map2 = mapinst.__getattribute__(attr2)

    # get fluctuation maps from each if that's the goal
    if fluct == True:
        map1 = map1 / np.nanmean(map1) - 1
        map2 = map2 / np.nanmean(map2) - 1

    # get cross-power spectrum
    Pk_3D = mapinst.fftsq_to_Pk*np.real(np.fft.rfftn(map1)*np.conj(np.fft.rfftn(map2)))
    kgrid = mapinst.kgrid_1d
    Pk_nmodes = np.histogram2d(mapinst.kgrid_2d[0][kgrid>0],
                               mapinst.kgrid_2d[1][kgrid>0],
                               bins=[mapinst.kperpbe,mapinst.kparbe],
                               weights=Pk_3D[kgrid>0])[0].T
    Pk = Pk_nmodes/mapinst.Nmodes

    return mapinst.kperpbe, mapinst.kparbe, Pk, mapinst.Nmodes

def map_to_linespec_2d(mapinst, params, fluct=False, logscale=True, attribute='map',
                       dk_scale=1, inputkbins=None):
    """
    autocorrelation power spectrum using 2d (cylindrical binning)
    this is just a convenience function to make calling easier
    """
    return map_to_xspec_arbitrary_2d(mapinst, attribute, attribute, params, 
                                     fluct=fluct, logscale=logscale, dk_scale=dk_scale,
                                     inputkbins=inputkbins)

    
# old stuff (keeping for compatibility for now)
def co_cat_xspec(mapinst):
    """
    cross-spectrum between LIM map and another fluctuation map
    (created from the galaxy catalog tracer):
    xcorr between mapinst.map and mapinst.catmap
    """
    tco = mapinst.map
    tcat = mapinst.catmap
    Pk_3D = mapinst.fftsq_to_Pk*np.real(
                np.fft.rfftn(tco)*np.conj(np.fft.rfftn(tcat)))
    k = mapinst.k
    kgrid = mapinst.kgrid
    kbins = mapinst.kbins
    Pk_nmodes = np.histogram(kgrid[kgrid>0],bins=kbins,weights=Pk_3D[kgrid>0])[0]
    if hasattr(mapinst,'Nmodes'):
        nmodes = mapinst.Nmodes
    else:
        nmodes = np.histogram(kgrid[kgrid>0],bins=kbins)[0]
    Pk = Pk_nmodes/nmodes
    #***
    # Pkvolcorr = Pk / mapinst.totalcovol
    
    return k,Pk,nmodes

def map_to_xspec(mapinst,Pkvec=False):
    """
    cross-correlation between LIM map and galaxy catalog:
    xcorr between mapinst.map ad mapinst.hit
    """
    t = mapinst.map
    hit = mapinst.hit
    Pk_3D = mapinst.fftsq_to_Pk*np.real(
                np.fft.rfftn(t)*np.conj(np.fft.rfftn(hit)))
    k = mapinst.k
    kgrid = mapinst.kgrid
    kbins = mapinst.kbins
    Pk_nmodes = np.histogram(kgrid[kgrid>0],bins=kbins,weights=Pk_3D[kgrid>0])[0]
    if hasattr(mapinst,'Nmodes'):
        nmodes = mapinst.Nmodes
    else:
        nmodes = np.histogram(kgrid[kgrid>0],bins=kbins)[0]
    Pk = Pk_nmodes/nmodes
    if Pkvec:
        return k,Pk,nmodes,Pk_3D
    else:
        return k,Pk,nmodes

def map_to_galspec(mapinst,Pkvec=False,attribute='hit'):
    """
    auto-power spectrum using the passed attribute (defaults to 'hit')
    (this is a copy of above with different defaults for backwards compatibility)
    """
    hit = getattr(mapinst, attribute)
    Pk_3D = mapinst.fftsq_to_Pk*np.abs(np.fft.rfftn(hit))**2
    k = mapinst.k
    kgrid = mapinst.kgrid
    kbins = mapinst.kbins
    Pk_nmodes = np.histogram(kgrid[kgrid>0],bins=kbins,weights=Pk_3D[kgrid>0])[0]
    if hasattr(mapinst,'Nmodes'):
        nmodes = mapinst.Nmodes
    else:
        nmodes = np.histogram(kgrid[kgrid>0],bins=kbins)[0]
    Pk = Pk_nmodes/nmodes
    if Pkvec:
        return k,Pk,nmodes,Pk_3D
    else:
        return k,Pk,nmodes

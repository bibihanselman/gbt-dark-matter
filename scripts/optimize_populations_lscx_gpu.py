import numpy as np
import matplotlib.pyplot as plt
import os
import random
import pandas as pd
import scipy
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib as mpl
from tqdm.auto import tqdm, trange
import json
from multiprocessing import Pool
from functools import partial
from numpy.polynomial import Polynomial
import math
from astropy.coordinates import SkyCoord
import gc
import argparse
from matplotlib.animation import FuncAnimation
from numba import jit, njit, prange, set_num_threads, objmode, cuda
import concurrent.futures
import time
from numba_progress import ProgressBar
import yaml
import datetime
from dateutil.relativedelta import relativedelta
import cupy as cp

# os.chdir('/home/bhanselman/bhanselman/scripts')
# from normalization_methods import *

# Constants
c = 299792
v_virial = 275 # km/s
v_earth  = 225 # km/s
dm_profile = 'nfw'

set_num_threads(20)

from scipy.integrate import quad

### Integrals
R_s = 7.9 # distance from the center of galaxy to the sun

# Parameters for Navarro-Frenk-White
rho_c_nfw = 1.4e7
r_c_nfw = 16.1

def r_prime(r, b, l):
    # find the coordinate-transformed radius
    return math.sqrt(r*r + R_s*R_s - 2*R_s*r*math.cos(b)*math.cos(l))

def nfw(r_prime):
    ratio = r_prime / r_c_nfw
    return rho_c_nfw / (ratio * (1+ratio) * (1+ratio))

def integrate(func, target_b_deg, target_l_deg, annihilation=False):
    target_b, target_l = math.radians(target_b_deg), math.radians(target_l_deg)
    def integrand(r):
        val = func(r_prime(r, target_b, target_l))
        return val*val if annihilation else val
    return quad(integrand, 0, float('inf'))

decay_amp = integrate(nfw, 90, 90)[0]
ann_amp = integrate(nfw, 90, 90, annihilation=True)[0]

decay_std = v_virial / (c*np.sqrt(3))
ann_std = v_virial / (c*np.sqrt(6))

def inject_template(xs, targ, bank_info, is_decay=True):
    amp_ratio = decay_amp if is_decay else ann_amp
    col_name = 'nfw' if is_decay else 'nfw_sq'
    std = decay_std if is_decay else ann_std

    theta = bank_info.loc[targ, 'theta']
    radians_from_v_earth = np.radians(theta)
    shift_factor = v_earth / c * np.cos(radians_from_v_earth)
    sig_loc = 1 + shift_factor
    integral = bank_info.loc[targ, col_name]
    sig_amp =  integral / amp_ratio * 1e-2 * (1 + shift_factor)
    sig_std = std * (1 + shift_factor)
    return 1 + sig_amp*np.exp(-(xs - sig_loc)**2 / (2*sig_std**2))

# Adapted from: https://gist.github.com/kadereub/9eae9cff356bb62cdbd672931e8e5ec4
@njit
def _coeff_mat(x, deg):
    mat_ = np.zeros(shape=(x.shape[0],deg + 1))
    const = np.ones_like(x)
    mat_[:,0] = const
    mat_[:, 1] = x
    if deg > 1:
        for n in range(2, deg + 1):
            mat_[:, n] = x**n
    return mat_
    
@jit
def _fit_x(a, b):
    # linalg solves ax = b
    det_ = np.linalg.lstsq(a, b)[0]
    return det_
 
@jit
def fit_poly(x, y, deg, w=None):
    a = _coeff_mat(x, deg)
    if w is not None:
        a *= w[:, np.newaxis]
        y *= w
    p = _fit_x(a, y)
    return p

@jit
def eval_polynomial(p, x):
    '''
    Compute polynomial P(x) where P is a vector of coefficients, highest
    order coefficient at P[0].  Uses Horner's Method.
    '''
    result = 0
    for coeff in p[::-1]:
        result = x * result + coeff
    return result

@njit(cache=True)
def normalize_weighted_numba(data, a=0.1, b=1, exterior=3, order=5, is_decay=True, template=False):
    """
    Standard rolling polynomial normalize procedure. Updated.
    """
    xs, ys = data
    
    freq_diff = xs[1] - xs[0]
    ys_copy = ys.copy()
    if not template:
        for i in range(16, len(ys)-16, 16):  # Excise the 4 unstable valley points in each coarse channel 
            ys_copy[i] = np.nan
            ys_copy[i+15] = np.nan
            ys_copy[i+1] = np.nan
            ys_copy[i+14] = np.nan
        
    normalized_spectrum = np.zeros(xs.shape[0])
    
    def get_sigma(center):
        if is_decay:
            sigma = v_virial*center/(c*np.sqrt(3))
        else:
            sigma = v_virial*center/(c*np.sqrt(6))
        return sigma

    def round_up_to_nearest_odd(number):
        ceiled_number = math.ceil(number)
        return int(ceiled_number + 1) if ceiled_number % 2 == 0 else int(ceiled_number)

    # Loop through the data points and divide each point by the polynomial 
    for i, x in enumerate(xs):
        center = 1 if template else x
        sigma = get_sigma(center)
        window = round_up_to_nearest_odd(2 * exterior * sigma / freq_diff)
        
        if (i < (window//2)) or (i >= len(xs) - (window//2 + 1)): 
            normalized_spectrum[i] = 1
            continue
            
        if np.isnan(ys[i]): # checking if the spectrum was nan BEFORE excising the coarse channel valleys
            normalized_spectrum[i] = np.nan
            continue

        ind_xs = np.arange(-(window//2), window//2+1).astype(np.float64)

        current_ys = ys_copy[i-window//2:i+window//2+1]
        idx = np.isfinite(current_ys)
        
        # Unweighted fit
        unweighted_p = fit_poly(ind_xs[idx], current_ys[idx], order)
        
        # Weighted fit
        weights = 1 - a*np.exp(-(freq_diff*ind_xs[idx])**2 / (2*b*sigma**2))
        weighted_p = fit_poly(ind_xs[idx], current_ys[idx], order, w=weights)

        unweighted = eval_polynomial(unweighted_p, 0) #np.poly1d(unweighted_params)
        weighted = eval_polynomial(weighted_p, 0) #np.poly1d(weighted_params)

        normalized_spectrum[i] = unweighted/weighted
        
    normalized = np.zeros((2, xs.shape[0]))
    normalized[0] = xs
    normalized[1] = normalized_spectrum

    return normalized

@njit(parallel=True)
def normalize_all_spectra(spectra, progress=None, b=1, exterior=3, is_decay=True, template=False):
    norm_spectra = np.empty((spectra.shape[0], spectra.shape[2]))
    for i in prange(norm_spectra.shape[0]):
        norm = normalize_weighted_numba(spectra[i], b=b, exterior=exterior, is_decay=is_decay, template=template)
        norm_spectra[i] = norm[1]
        if progress is not None:
            progress.update(1)
    return norm_spectra

##### QUALITY CUT #####

@njit(nogil=True, parallel=True)
def quality_cut(freqs, spectra, progress=None, freq_diff=1500/8192, rho=0.1):
    mads = np.empty_like(spectra)

    for i in prange(spectra.shape[0]):
        for j in range(len(freqs)):
            half_width_bin = int(2 * factor * freqs[j] / freq_diff)
            window = spectra[i][max(0, j-half_width_bin):min(len(freqs)-1, j+half_width_bin)]
            devs = np.zeros(len(window))
            for k in range(len(window)):
                devs[k] = np.abs(window[k]-1)
            mads[i, j] = np.nanmedian(devs)
        
        if progress is not None:
            progress.update(1)
    
    quantiles = np.empty_like(mads)
    for i in prange(mads.shape[1]):
        quantile = np.nanquantile(mads[:, i], 1-rho)
        quantiles[:, i] = quantile
    new_spectra = np.where(mads > quantiles, np.nan, spectra)
    
    return new_spectra

def build_asymmetry(specs, state, mask, time_mask=None):
    '''Form asymmetry from a given state.'''

    if time_mask is not None:
        inner_mean_pre = np.nanmean(specs[(state == 1) & mask & time_mask], axis=0)
        inner_mean_post = np.nanmean(specs[(state == 1) & mask & ~time_mask], axis=0)
        outer_mean_pre = np.nanmean(specs[(state == 1) & ~mask & time_mask], axis=0)
        outer_mean_post = np.nanmean(specs[(state == 1) & ~mask & ~time_mask], axis=0)

        asymmetry = (inner_mean_pre + inner_mean_post - outer_mean_pre - outer_mean_post) / (inner_mean_pre + inner_mean_post + outer_mean_pre + outer_mean_post)

    else:
        inner_mean = np.nanmean(specs[(state == 1) & mask], axis=0)
        outer_mean = np.nanmean(specs[(state == 1) & ~mask], axis=0)

        asymmetry = (inner_mean - outer_mean) / (inner_mean + outer_mean)

    return asymmetry

def wammsd_dynamic(asymmetry, freqs, freq_diff, factor, filt):
    '''Weighted average moving median squared deviation. Window width is in MHz.'''
    
    wammsd = 0.0
    for i in range(len(freqs)):
    #for i, freq in enumerate(freqs):
        half_width_bin = int(2 * factor * freqs[i] / freq_diff)
        window = asymmetry[max(0, i-half_width_bin):min(len(freqs)-1, i+half_width_bin)]
        devs = cp.abs(window) ** 2
        term = cp.nanmedian(devs) * filt[i]
        if not math.isnan(term):
            wammsd += term

    return wammsd

def objective_wammsd(
    xs,
    spectra,
    template_spectra,
    inner_all_mask,
    nan_mask,
    freqs,
    indices,
    filt,
    time_mask=None,
    batch_size=512,
):
    '''The objective function.'''

    if time_mask is not None:
        spectra_inner_pre = cp.ascontiguousarray(spectra[inner_all_mask & time_mask])
        spectra_inner_post = cp.ascontiguousarray(spectra[inner_all_mask & ~time_mask])
        spectra_outer_pre = cp.ascontiguousarray(spectra[~inner_all_mask & time_mask])
        spectra_outer_post = cp.ascontiguousarray(spectra[~inner_all_mask & ~time_mask])
        template_spectra_inner_pre = cp.ascontiguousarray(template_spectra[inner_all_mask & time_mask])
        template_spectra_inner_post = cp.ascontiguousarray(template_spectra[inner_all_mask & ~time_mask])
        template_spectra_outer_pre = cp.ascontiguousarray(template_spectra[~inner_all_mask & time_mask])
        template_spectra_outer_post = cp.ascontiguousarray(template_spectra[~inner_all_mask & ~time_mask]) 

        nan_mask_inner_pre = nan_mask[inner_all_mask & time_mask]
        nan_mask_inner_post = nan_mask[inner_all_mask & ~time_mask]
        nan_mask_outer_pre = nan_mask[~inner_all_mask & time_mask]   
        nan_mask_outer_post = nan_mask[~inner_all_mask & ~time_mask]   
    
    else:
        spectra_inner = cp.ascontiguousarray(spectra[inner_all_mask])
        spectra_outer = cp.ascontiguousarray(spectra[~inner_all_mask])
        template_spectra_inner = cp.ascontiguousarray(template_spectra[inner_all_mask])
        template_spectra_outer = cp.ascontiguousarray(template_spectra[~inner_all_mask])

        nan_mask_inner = nan_mask[inner_all_mask]
        nan_mask_outer = nan_mask[~inner_all_mask]

    objective = cp.ones(xs.shape[0])

    for i in range(0, xs.shape[0], batch_size):
        if time_mask is not None:
            xs_temp = xs[i:i+batch_size]

            xs_inner_pre64 = xs_temp[:, inner_all_mask & time_mask].astype(cp.float64)
            xs_inner_post64 = xs_temp[:, inner_all_mask & ~time_mask].astype(cp.float64)
            xs_outer_pre64 = xs_temp[:, ~inner_all_mask & time_mask].astype(cp.float64)
            xs_outer_post64 = xs_temp[:, ~inner_all_mask & ~time_mask].astype(cp.float64)
            xs_inner_pre32 = xs_inner_pre64.astype(cp.float32)
            xs_inner_post32 = xs_inner_post64.astype(cp.float32)
            xs_outer_pre32 = xs_outer_pre64.astype(cp.float32)
            xs_outer_post32 = xs_outer_post64.astype(cp.float32)

            # Numerator
            inner_mean_pre = cp.matmul(xs_inner_pre64, template_spectra_inner_pre) / (cp.sum(xs_inner_pre32, axis=1)[:, cp.newaxis]) # no nanmask for templates
            inner_mean_post = cp.matmul(xs_inner_post64, template_spectra_inner_post) / (cp.sum(xs_inner_post32, axis=1)[:, cp.newaxis]) # no nanmask for templates
            outer_mean_pre = cp.matmul(xs_outer_pre64, template_spectra_outer_pre) / (cp.sum(xs_outer_pre32, axis=1)[:, cp.newaxis])
            outer_mean_post = cp.matmul(xs_outer_post64, template_spectra_outer_post) / (cp.sum(xs_outer_post32, axis=1)[:, cp.newaxis])

            template = (inner_mean_pre + inner_mean_post - outer_mean_pre - outer_mean_post) / (inner_mean_pre + inner_mean_post + outer_mean_pre + outer_mean_post)
            
            template_integral = cp.sum(template ** 2, axis=1)

            del inner_mean_pre, inner_mean_post, outer_mean_pre, outer_mean_post, template

            # Denominator
            inner_mean_pre = cp.matmul(xs_inner_pre64, spectra_inner_pre) / cp.matmul(xs_inner_pre32, nan_mask_inner_pre)
            inner_mean_post = cp.matmul(xs_inner_post64, spectra_inner_post) / cp.matmul(xs_inner_post32, nan_mask_inner_post)
            outer_mean_pre = cp.matmul(xs_outer_pre64, spectra_outer_pre) / cp.matmul(xs_outer_pre32, nan_mask_outer_pre)
            outer_mean_post = cp.matmul(xs_outer_post64, spectra_outer_post) / cp.matmul(xs_outer_post32, nan_mask_outer_post)

            asymmetry = (inner_mean_pre + inner_mean_post - outer_mean_pre - outer_mean_post) / (inner_mean_pre + inner_mean_post + outer_mean_pre + outer_mean_post)

            del inner_mean_pre, inner_mean_post, outer_mean_pre, outer_mean_post

        else:
            xs_temp = xs[i:i+batch_size]

            xs_inner64 = xs_temp[:, inner_all_mask].astype(cp.float64)
            xs_outer64 = xs_temp[:, ~inner_all_mask].astype(cp.float64)
            xs_inner32 = xs_inner64.astype(cp.float32)
            xs_outer32 = xs_outer64.astype(cp.float32)

            # Numerator
            inner_mean = cp.matmul(xs_inner64, template_spectra_inner) / (cp.sum(xs_inner32, axis=1)[:, cp.newaxis]) # no nanmask for templates
            outer_mean = cp.matmul(xs_outer64, template_spectra_outer) / (cp.sum(xs_outer32, axis=1)[:, cp.newaxis])
            template = (inner_mean - outer_mean) / (inner_mean + outer_mean)
            
            template_integral = cp.sum(template ** 2, axis=1)

            del inner_mean, outer_mean, template

            # Denominator
            inner_mean = cp.matmul(xs_inner64, spectra_inner) / cp.matmul(xs_inner32, nan_mask_inner)
            outer_mean = cp.matmul(xs_outer64, spectra_outer) / cp.matmul(xs_outer32, nan_mask_outer)
            asymmetry = (inner_mean - outer_mean) / (inner_mean + outer_mean)

            del inner_mean, outer_mean

        asym_msd = cp.hstack((asymmetry ** 2, cp.full((asymmetry.shape[0], 1), cp.nan))) # add a nan column for indexing
        
        del asymmetry
        
        denom = cp.zeros_like(template_integral)

        windows = asym_msd[:, indices]
        msd = cp.nanmedian(windows, axis=2, overwrite_input=True)
        msd_zero = cp.where(cp.isnan(msd), 0, msd)
        terms = msd_zero * filt[None, :]
        denom += np.sum(terms, axis=1)

        objective[i:i+batch_size] = template_integral / denom

    return objective

def cross_entropy(
    f,
    n_pop,
    rho,
    n_gen,
    p0,
    d,
    spectra,
    template_spectra,
    mask,
    spec_nan_mask,
    indices,
    alpha=1,
    freqs=None,
    time_mask=None
):
    '''
    Implementation of cross-entropy method for combinatorial optimization of Bernoulli vectors.

    Parameters
    ---
    f: callable
        Performance function (to be maximized).
    n_pop: int
        Vector sample size.
    rho: float
        Quantile of elite performances.
    n_gen: int
        Number of generations.
    p0: array_like, shape (M,)
        Initial probability vector for binary vectors of size M.
    d: int
        Stopping parameter.
    alpha: float, optional
        Alpha value for smooth probability vector updating. Default 1 (no smooth updating).

    Returns
    ---
    x_best: np.ndarray
        Vector with the best performance.
    f_best: np.ndarray
        Best performance.
    perfs: np.ndarray
        History of the best performance at each iteration.
    '''
    states = np.zeros((n_gen, n_pop))
    perfs = np.zeros(n_gen)
    x_best = np.zeros(n_pop, dtype=np.int64)
    f_best = 0

    cp.random.seed(42) # For reproducibility

    start_time = time.perf_counter()

    for i in range(n_gen):
        # Generate vectors
        xs_d = cp.random.binomial(n=1, p=p0, size=(n_pop, len(p0)))

        # Calculate performances
        # with cp.cuda.Device(device_id):
        fs_d = f(
            xs=xs_d,
            spectra=uninj_norm_spectra_d,
            template_spectra=template_spectra_d,
            inner_all_mask=mask_d,
            nan_mask=spec_nan_mask,
            freqs=freqs_d,
            indices=indices_d,
            filt=filt_d,
            time_mask=time_mask               
        )

        # Elite sample
        gamma = cp.quantile(fs_d, 1 - rho) #1 - float(n_elite) / float(n_pop))
        elite = xs_d[fs_d >= gamma]

        # Save best performance
        f_cand = float(cp.max(fs_d))
        #print(f'{i+1}/1000')
        t = datetime.timedelta(seconds=time.perf_counter() - start_time)
        print(f'{i}/1000: {t}')
        print(f_cand)
        perfs[i] = f_cand
        states[i] = cp.asnumpy(xs_d[cp.argmax(fs_d)])
        if f_cand > f_best:
            f_best = f_cand
            x_best = xs_d[cp.argmax(fs_d)]

        # Update probabilities - weighted average
        p = cp.empty(len(p0), dtype=np.float64)
        weights = fs_d[fs_d >= gamma]
        p = cp.average(elite, weights=weights, axis=0)
        p0 = alpha * p + (1 - alpha) * p0 # Smooth updating

        # Convergence check
        if (i >= d) and np.all(f_cand == perfs[i-d:i]): # Last d iterations
            print(f'Converged at iteration {i}!')
            # Truncate perfs at the current iteration
            perfs = perfs[:i]
            states = states[:i, :]
            break
    
    x_best = cp.asnumpy(x_best)
    return x_best, f_best, states, perfs

if __name__ == '__main__':
    np.set_printoptions(threshold=np.inf)
    
    plt.rcParams.update({'font.size': 14, 'axes.labelsize': 14})

    parser = argparse.ArgumentParser()
    parser.add_argument('name', help='name of analysis run')
    parser.add_argument('-d', '--decay', action='store_true', help='perform decay instead of annihilation search')
    parser.add_argument('-n', '--ndev', default=0, type=int, help='device id')
    args = parser.parse_args()

    device_id = args.ndev
    cp.cuda.runtime.setDevice(device_id)

    is_decay = args.decay
    case = 'decay' if is_decay else 'ann'

    name = args.name
    
    info_path = '/datax/scratch/bibih/lscx_081526/all_lscx_info.csv'
    data_dir = '/datax/scratch/bibih/lscx_081526/data/preprocessed'
    norm_dir = f'/datax/scratch/bibih/lscx_081526/data/normalized_cut/{case}'

    info = pd.read_csv(info_path, sep='\t')

    # Factor for dynamic wammsd
    num = 3 if is_decay else 6
    factor = v_earth / c + (v_virial / (c*np.sqrt(num)) * 3) * (1 + v_earth / c)

    # Initial probability
    p_i = 0.2 # 0.2

    print(f'v_vir={v_virial}, v_earth={v_earth}')
    start_time = time.perf_counter()

    for bank in range(10):
        opt_dir = f'/datax/scratch/bibih/lscx_081526/target_selection/{name}/{case}/{bank}'
        os.makedirs(opt_dir, exist_ok=True)

        # Bank info
        bank_dir = os.path.join(data_dir, str(bank)) #norm_dir
        bank_info = info[info['time'].apply(lambda l: l + '.npy').isin(os.listdir(bank_dir))]
        print(len(bank_info))

        # All bank spectra, full range
        files = bank_info['time'].apply(lambda l: l + '.npy')

        # Normalized uninjected spectra
        uninj_spectra = np.array([np.load(os.path.join(bank_dir, file)) for file in files])
        freqs = uninj_spectra[0][0]
        freq_diff = freqs[1] - freqs[0]

        if os.path.exists(os.path.join(opt_dir, 'uninj_norm_spectra.npy')):
            print('Loading uninj norm spectra')
            uninj_norm_spectra = np.load(os.path.join(opt_dir, 'uninj_norm_spectra.npy'))
        else:
            print('Normalizing uninjected')
            
            # Normalize
            with ProgressBar(total=len(files)) as progress:
                uninj_norm_spectra = normalize_all_spectra(uninj_spectra, progress=progress, b=1, exterior=3, is_decay=is_decay)
            
            # Quality cut
            with ProgressBar(total=len(files)) as progress:
                uninj_norm_spectra = quality_cut(xs, uninj_norm_spectra, progress=progress)            

            # Save!
            np.save(os.path.join(opt_dir, 'uninj_norm_spectra.npy'), uninj_norm_spectra)
        
        # uninj_norm_spectra = np.array([spec[1] for spec in uninj_spectra])

        # Templates
        if os.path.exists(os.path.join(opt_dir, 'template_spectra.npy')):
            print('Loading template spectra')
            template_spectra = np.load(os.path.join(opt_dir, 'template_spectra.npy'))
        else:
            # Injections
            xs = np.linspace(1-3*factor, 1+3*factor, 500)
            bank_info_idx = bank_info.set_index('time')
            inj_spectra = np.array([inject_template(xs, targ, bank_info_idx) for targ in bank_info_idx.index])
            print('Normalizing templates')
            with ProgressBar(total=len(files)) as progress:
                template_spectra = normalize_all_spectra(inj_spectra, progress=progress, b=1, exterior=3, is_decay=is_decay, template=True)
            np.save(os.path.join(opt_dir, 'template_spectra.npy'), template_spectra)
        
        # Convert nans to 0s for dot product
        uninj_norm_spectra_d = cp.ascontiguousarray(cp.asarray(uninj_norm_spectra))
        uninj_norm_spectra_d = cp.where(np.isnan(uninj_norm_spectra_d), 0, uninj_norm_spectra_d)
        template_spectra_d = cp.ascontiguousarray(cp.asarray(template_spectra))
        template_spectra_d = cp.where(np.isnan(template_spectra_d), 0, template_spectra_d)

        spec_nan_mask_d = cp.ascontiguousarray((uninj_norm_spectra_d != 0).astype(cp.float32))

        # Transfer other arrays to GPU
        # Time mask if bank >= 6
        if bank >= 6:
            time_mask = bank_info['epoch'].apply(lambda x: int(x[4:6]) < 23).to_numpy()
            time_mask_d = cp.asarray(time_mask)
        freqs_d = cp.asarray(freqs)
        
        # Set up indices
        # Precompute fast WAMMSD points
        freq_sample = []
        i = 0
        while i < 8192:
            half_width_bin = int(2 * factor * freqs[i] / freq_diff)
            freq_sample.append(i)
            i += half_width_bin
        freq_sample_array = np.array(freq_sample)
        half_width_bins = (2 * factor * freqs[freq_sample_array] / freq_diff).astype(int)
        lengths = np.array([min(len(freqs), i+half_width_bin+1) - max(0, i-half_width_bin) for i, half_width_bin in zip(freq_sample_array, half_width_bins)])
        indices = np.full((len(freq_sample_array), max(lengths)), len(freqs))
        for i in range(len(freq_sample_array)):
            length = lengths[i]
            indices[i, :length] = np.arange(max(0, freq_sample_array[i]-half_width_bins[i]), min(len(freqs), freq_sample_array[i]+half_width_bins[i]+1))
        indices_d = cp.asarray(indices)

        # Set up filter
        def filter(i, length):
            if i < (length / 8):
                return 8 * i / length
            elif i > (7 * length / 8):
                return 8 * (1 - i / length)
            else:
                return 1

        filt = np.array([filter(i, len(freqs)) for i in freq_sample_array])

        blanking_ranges = [
            [
                (750, 1320),
                (1520, 1660),
                (1880, 2260)
            ],
            [
                (1650, 1950),
                (2170, 2260),
                (2310, 2520),
                (2720, 3160)
            ],
            [
                (3560, 4200),
                (7970, 8440)
            ],
            [
                (7500, 8160),
                (10430, 10600),
                (11500, 12380)
            ]
        ]
        start_banks = [0, 1, 2, 6]
        band_idx = max([i for i, start_bank in enumerate(start_banks) if start_bank <= bank])
        filt = np.where(
            np.any(
                [
                    (freqs[freq_sample_array] > blank[0]) & (freqs[freq_sample_array] < blank[1])
                    for blank in blanking_ranges[band_idx]
                ],
                axis=0
            ),
            0.0,
            filt
        )
        filt_d = cp.asarray(filt)
    
        for asym_type in ['doppler', 'intensity']:
            asym_dir = os.path.join(opt_dir, asym_type)
            os.makedirs(asym_dir, exist_ok=True)

            # Doppler/intensity mask
            inner_all_mask = (bank_info['theta'] < 90).to_numpy() if asym_type == 'doppler' else (bank_info['phi'] < 90).to_numpy()
            mask_d = cp.asarray(inner_all_mask)

            if os.path.exists(os.path.join(asym_dir, 'best_state.npy')):
                print('Optimization already complete; loading in results.')
                state_best = np.load(os.path.join(asym_dir, 'best_state.npy'))
                #states = np.load(os.path.join(asym_dir, 'states.npy'))
                perfs = np.load(os.path.join(asym_dir, 'perfs.npy'))
            else:
                p0 = p_i * cp.ones(len(bank_info)) # 0.5

                # Run optimization
                state_best, f_best, states, perfs = cross_entropy(#mimic(#cross_entropy(
                    objective_wammsd,
                    len(p0),
                    0.01,
                    1000,
                    p0,
                    3,
                    uninj_norm_spectra_d,
                    template_spectra_d,
                    mask_d,
                    spec_nan_mask_d,
                    indices_d,
                    alpha=0.5,
                    freqs=freqs_d,
                    time_mask=None if bank < 6 else time_mask_d
                    # factor=factor,
                    # freq_diff=freq_diff
                )

                # Save optimization results
                np.save(os.path.join(asym_dir, 'best_state.npy'), state_best)
                np.save(os.path.join(asym_dir, 'states.npy'), states)
                np.save(os.path.join(asym_dir, 'perfs.npy'), perfs)

            # Save plot of best asymmetry (with old for comparison)
            aya_mask = (bank_info['theta'] < 65).to_numpy() if asym_type == 'doppler' else inner_all_mask
            state_aya = np.ones(len(bank_info)) if asym_type == 'doppler' else np.where(bank_info['phi'].between(70,115), 0, 1)
            asymmetry_aya = build_asymmetry(uninj_norm_spectra, state_aya, aya_mask, time_mask=None if bank < 6 else time_mask)
            asymmetry_best = build_asymmetry(uninj_norm_spectra, state_best, inner_all_mask, time_mask=None if bank < 6 else time_mask)
            condition = np.any(
                [
                    (freqs > blank[0]) & (freqs < blank[1])
                    for blank in blanking_ranges[band_idx]
                ],
                axis=0
            )
            asymmetry_aya = np.where(condition, np.nan, asymmetry_aya)
            asymmetry_best = np.where(condition, np.nan, asymmetry_best)
            mad_aya = np.nanmedian(np.abs(asymmetry_aya - np.nanmedian(asymmetry_aya)))
            mad_best = np.nanmedian(np.abs(asymmetry_best - np.nanmedian(asymmetry_best)))
            
            fig, ax = plt.subplots()
            ax.plot(freqs, asymmetry_aya, label=f'aya; MAD={mad_aya:.3g}')
            ax.plot(freqs, asymmetry_best, label=f'best; MAD={mad_best:.3g}')
            ax.set_xlabel(r'$\nu$ [MHz]', fontsize=18)
            ax.set_ylabel(f'{asym_type.capitalize()} Asymmetry', fontsize=18)
            ax.set_ylim(np.nanpercentile(asymmetry_aya, 2), np.nanpercentile(asymmetry_aya, 98))
            for left, right in blanking_ranges[band_idx]:
                ax.axvspan(left, right, color='red', alpha=.3)
            ax.set_xlim(freqs[0], freqs[-1])
            ax.legend()
            fig.savefig(os.path.join(asym_dir, 'best_asymmetry_plot.png'), dpi=300, bbox_inches='tight')
            np.save(os.path.join(asym_dir, 'best_asymmetry.npy'), np.array([freqs, asymmetry_best]))

            # Save trace plot
            fig, ax = plt.subplots()
            ax.plot(range(1, len(perfs)+1), perfs, c='k')
            ax.set_xlim(1, len(perfs)+1)
            ax.set_xlabel('Generation', fontsize=18)
            ax.set_ylabel('Performance', fontsize=18)
            fig.savefig(os.path.join(asym_dir, 'trace.png'), dpi=300, bbox_inches='tight')

            # Save sky plot of best state
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='aitoff')
            ax.grid(zorder=0)

            inner = (state_best == 1) & inner_all_mask
            outer = (state_best == 1) & ~inner_all_mask
            inner_info = bank_info[inner]
            outer_info = bank_info[outer]
            inner_gal = SkyCoord(inner_info['l'], inner_info['b'], unit='deg', frame='galactic')
            outer_gal = SkyCoord(outer_info['l'], outer_info['b'], unit='deg', frame='galactic')
            inner_sc = ax.scatter(inner_gal.l.wrap_at('180d').radian, inner_gal.b.radian, s=10, marker='*', c='k', label='forward')
            outer_sc = ax.scatter(outer_gal.l.wrap_at('180d').radian, outer_gal.b.radian, s=10, marker='*', c='gray', label='backward')
            
            if asym_type == 'doppler':
                # DOPPLER
                ax.plot([0, 0], [np.pi/2, -np.pi/2], c='r', label=r'$\theta=90^{\circ}$')
            else:
                # INTENSITY
                ax.plot([-np.pi/2, -np.pi/2], [-np.pi/2, np.pi/2], c='r')
                ax.plot([np.pi/2, np.pi/2], [np.pi/2, -np.pi/2], c='r', label=r'$\phi=90^{\circ}$')

            ax.legend(bbox_to_anchor=(0.8, 0.1))
            ax.set_title(f'inner={sum(inner)}, outer={sum(outer)}', fontsize=14)
            fig.savefig(os.path.join(asym_dir, 'aitoff_best_state.png'), dpi=300, bbox_inches='tight')

    t = datetime.timedelta(seconds=time.perf_counter() - start_time)
    print(f'Optimization complete in {t}')
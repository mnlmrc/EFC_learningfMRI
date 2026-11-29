import argparse
import EFC_learningfMRI.globals as gl
import EFC_learningfMRI.util as util
import os
import pandas as pd
import numpy as np
import warnings
from scipy.stats import rankdata, kendalltau

from EFC_learningfMRI.util import lowpass_fir, get_trained_and_untrained, make_cond_vec, session_index

def calc_md(X):
    N, m = X.shape
    F1 = X[0]
    FN = X[-1] - F1  # Shift the end point

    shifted_matrix = X - F1  # Shift all points

    d = list()

    for t in range(1, N - 1):
        Ft = shifted_matrix[t]

        # Project Ft onto the ideal straight line
        proj = np.dot(Ft, FN) / np.dot(FN, FN) * FN

        # Calculate the Euclidean distance
        d.append(np.linalg.norm(Ft - proj))

    d = np.array(d)
    MD = d.mean()

    return MD


def load_mov(filename):
    """
    load .mov file of one block

    :return:
    """

    try:
        with open(filename, 'rt') as fid:
            trial = 0
            A = []
            for line in fid:
                if line.startswith('Trial'):
                    #print(f'load_mov...reading trial: {trial}')
                    trial_number = int(line.split(' ')[1])
                    trial += 1
                    if trial_number != trial:
                        warnings.warn('Trials out of sequence')
                        trial = trial_number
                    A.append([])
                else:
                    # Convert line to a numpy array of floats and append to the last trial's list
                    data = np.fromstring(line, sep=' ')
                    if A:
                        A[-1].append(data)
                    else:
                        # This handles the case where a data line appears before any 'Trial' line
                        warnings.warn('Data without trial heading detected')
                        A.append([data])

            # Convert all sublists to numpy arrays
            mov = [np.array(trial_data) for trial_data in A]
            # # vizForce = [np.array(trial_data)[:, 9:] for trial_data in A]
            # state = [np.array(trial_data) for trial_data in A]

    except IOError as e:
        raise IOError(f"Could not open {filename}") from e

    return np.concatenate(mov, axis=0)


def force_patterns(force, sn, metric, session='all', repetition='all'):
    """Force patterns of one participant, laid out like the ROI betas.

    The five fingers take the place of the voxels, so the returned triple can be
    handed straight to :func:`calc_G`. The layout mirrors the neural pipeline:
    chords are relabelled 0-7 with this participant's *trained* chords first (see
    ``get_trained_and_untrained``), and the conditions are the same
    ``'session,chord'`` strings ``RegInfo.cond_vec`` builds — so the G comes out
    8x8 within a session and 24x24 across, with the same rows in the same order
    as the ROI Gs.

    ``session`` and ``repetition`` are filtered here rather than in ``calc_G``: the
    repetitions have to be averaged after the selection, not before. Pass the result
    to ``calc_G`` with its own filters left at 'all' — filtering twice is harmless
    (``runs_to_keep`` reads the session off ``cond_vec``, so it handles the force
    table's uneven runs), but it is the averaging here that does the work.

    Args:
        force:      the table from :func:`load_force`.
        sn:         participant number.
        metric:     force measure, one of 'abs', 'der', 'der_peak'.
        session:    3, 9, 23, or 'all'.
        repetition: 1, 2, or 'all'. With 'all' the two repetitions of a run are
                    averaged, giving one pattern per run x chord.

    Returns:
        (data, cond_vec, part_vec): ``data`` is (n_obs, 5), ``cond_vec`` the
        condition strings and ``part_vec`` the run numbers, made unique across
        sessions (BN restarts at 1 in every session).
    """
    cols = [f'{finger}_{metric}' for finger in gl.fingers]

    df = force[force.subNum == sn]
    if session != 'all':
        df = df[df.session == session]
    if repetition != 'all':
        df = df[df.Repetition == repetition]

    # one pattern per run x chord: averages the two repetitions when both are kept,
    # and is a no-op once a single repetition has been selected
    df = df.groupby(['session', 'BN', 'chordID'], as_index=False, observed=True)[cols].mean()

    data = df[cols].to_numpy()

    slot_of  = {chord: i for i, chord in enumerate(np.asarray(get_trained_and_untrained(sn), dtype=int))}

    sess_idx = df.session.map(session_index)
    cond_vec = make_cond_vec(sess_idx, df.chordID.astype(int).map(slot_of))
    part_vec = (sess_idx * 100 + df.BN).to_numpy()   # BN restarts at 1 every session

    return data, cond_vec, part_vec


def find_sustained_threshold_crossing(F, chordID, threshold_instr, threshold_uninstr, fsample, duration_ms=600):
    """
    Find the first timepoint at which all instructed fingers exceed threshold_instr while
    all uninstructed fingers stay below threshold_uninstr, and this holds for duration_ms.

    Parameters:
    - F: np.ndarray of shape (timepoints, fingers), absolute force
    - chordID: int, chord code (1 extension, 2 flexion, 9 uninstructed)
    - threshold_instr: float, force the instructed fingers must exceed
    - threshold_uninstr: float, force the uninstructed fingers must stay below
    - fsample: float, the sampling frequency in Hz
    - duration_ms: float, duration in milliseconds the condition must hold

    Returns:
    - int: index of the first timepoint meeting the condition, or -1 if not found
    """
    n_samples = int((duration_ms / 1000) * fsample)
    channels_instr   = [i for i, c in enumerate(str(chordID)) if c in ('1', '2')]
    channels_uninstr = [i for i, c in enumerate(str(chordID)) if c == '9']

    # True only if all instructed fingers are above and all uninstructed fingers below threshold
    in_target = np.all(F[:, channels_instr] > threshold_instr, axis=1) & \
                np.all(F[:, channels_uninstr] < threshold_uninstr, axis=1)

    # Convolve with a flat window of size n_samples
    sustained = np.convolve(in_target.astype(int), np.ones(n_samples, dtype=int), mode='valid')

    # Find first timepoint where all values in the window are True (i.e. sum == n_samples)
    idx = np.where(sustained == n_samples)[0]

    if len(idx) > 0:
        return int(idx[0])
    else:
        return -1


def _find_blocks(path, prefix, ext='.mov'):
    """find blocks available as .mov on a specified path and starting with a certain prefix."""
    files = [f for f in os.listdir(path) if f.startswith(prefix) and f.endswith(ext)]
    return sorted(int(f.split('_')[-1].split('.')[0]) for f in files)


def analyse_trial(F, chordID, n_ord=4, cutoff=5, fsample=gl.fsample['force']):

    # init trial as successful
    trialPoint = 1

    # filter raw forces
    F_filt = lowpass_fir(F, n_ord=n_ord, cutoff=cutoff, fsample=fsample, axis=0)
    
    # absolute force
    F_abs = np.abs(F_filt)

    # calculate derivative of filtered forces
    F_der = np.gradient(F_filt, 1 / fsample, axis=0)

    # absolute derivative
    F_der_abs    = np.abs(F_der)

    # # peak of absolute derivative
    # F_der_peak   = F_der_abs.max(axis=0)

    # find sample at which the participant start executing the chord and holds it for at least 600ms
    ET_samples = find_sustained_threshold_crossing(np.abs(F_filt), chordID, gl.ftarget, gl.fthresh, fsample=fsample)
    
    # if participant is unable to hold the chord for at least 600ms trial is unsuccessful
    if ET_samples < 0:
        trialPoint = 0

    # first sample at which any finger leaves the baseline area (±gl.fthresh)
    crossings  = np.flatnonzero(np.any(np.abs(F_filt) > gl.fthresh, axis=1))
    RT_samples = int(crossings[0]) if crossings.size else -1

    # if participant starts during plan time trial is unsuccessful
    if RT_samples < gl.fsample['force'] * gl.plan_time:
        trialPoint = 0

    # execution time should be always bigger than reaction time (in a succesful trial)
    if trialPoint==1:
        assert ET_samples > RT_samples

    # single trial metrics
    MD = calc_md(F_filt[RT_samples:ET_samples]) if trialPoint==1 else np.nan
    ET = (ET_samples - RT_samples) / gl.fsample['force'] if trialPoint==1 else np.nan
    RT = RT_samples / gl.fsample['force'] if trialPoint==1 else np.nan
    F_avg         = F_filt[RT_samples:].mean(axis=0)
    F_abs_avg     = F_abs[RT_samples:].mean(axis=0)
    F_der_abs_avg = F_der_abs[RT_samples:].mean(axis=0)

    trial_dict = {
        'trialPoint'   : trialPoint,
        'MD'           : MD,
        'ET'           : ET,
        'RT'           : RT,
        'F_avg'        : F_avg,
        'F_abs_avg'    : F_abs_avg,
        'F_der_abs_avg': F_der_abs_avg,
        'RT_samples'   : RT_samples,
        'ET_samples'   : ET_samples,
    }

    return trial_dict


def scale_by_final(F, chordID, stop):
    """Divide the force of one trial by its level at the end of the movement.

    Each instructed finger is divided by its own final |force|, so it ends at +1
    (extension) or -1 (flexion) whatever the force it was held at. The uninstructed
    fingers end near zero, so dividing them by their own final force would blow them
    up; they are divided by the mean final |force| of the instructed fingers instead,
    i.e. expressed relative to the force the chord was produced with.

    Args:
        F:       (timepoints, fingers) force of one trial.
        chordID: chord code, one digit per finger (1 extension, 2 flexion, 9 none).
        stop:    last sample of the movement (ET), where the final force is read.

    Returns:
        (timepoints, fingers) scaled force.
    """
    final      = np.abs(F[stop])                                       # |force| of each finger at ET
    digits     = list(str(chordID))
    instructed = np.array([d != '9' for d in digits])

    chord_gain = final[instructed].mean()
    scale      = np.full(F.shape[1], chord_gain)
    scale[instructed] = final[instructed]

    F_scaled = F / scale

    return F_scaled


def time_normalise(F, start, stop, n_points=100, method='time'):
    """Resample the movement window of one trial onto a common 0-1 axis.

    method='time': the axis is time. All fingers are warped by the same linear map,
    so the lags between fingers are kept as fractions of the movement: a finger that
    starts at 40% of the movement stays at 40% however fast the trial was. Removes a
    uniform speed-up only.

    method='path': the axis is the distance travelled along the path the five forces
    trace (cumulative Euclidean length, divided by the total). Removes any change in
    speed, uniform or not -- a pause adds no length and drops out -- and keeps only the
    path's geometry: fingers moved one after another trace an L, fingers moved together
    a diagonal.

    Args:
        F:        (timepoints, fingers) force of one trial.
        start:    first sample of the movement (RT).
        stop:     last sample of the movement (ET), included.
        n_points: samples of the normalised trajectory.
        method:   'time' or 'path'.

    Returns:
        (n_points * fingers,) vector, finger-major: the n_points of the thumb first,
        then the index, and so on.
    """
    segment   = F[start:stop + 1]
    n_samples = segment.shape[0]
    n_fingers = segment.shape[1]
    t_new     = np.linspace(0, 1, n_points)

    if method == 'time':
        t_old = np.linspace(0, 1, n_samples)
    elif method == 'path':
        steps    = np.diff(segment, axis=0)
        step_len = np.linalg.norm(steps, axis=1)
        s        = np.concatenate([[0], np.cumsum(step_len)])
        t_old    = s / s[-1]
        # np.interp needs a strictly increasing axis: drop samples where the force did not move
        moved    = np.concatenate([[True], step_len > 0])
        t_old    = t_old[moved]
        segment  = segment[moved]
    else:
        raise ValueError(f"method must be 'time' or 'path', got {method!r}")

    resampled = np.empty((n_points, n_fingers))
    for f in range(n_fingers):
        resampled[:, f] = np.interp(t_new, t_old, segment[:, f])

    by_finger = resampled.T                  # (fingers, n_points)
    vector    = by_finger.reshape(-1)        # finger-major concatenation

    return vector


def session_trajectories(sn, session, method='time', scale=True, n_points=100, cutoff=15, n_ord=4, fsample=gl.fsample['force']):
    """Normalised force trajectory of every trial of one participant x session.

    The movement window (RT to ET) is found exactly as in :func:`analyse_trial`, on
    the 5 Hz filtered force, so it matches the ET in the behaviour tables. The
    trajectory itself is cut from the signed force filtered at ``cutoff``: a higher
    cutoff than 5 Hz keeps the lags between fingers in the short trials of late
    sessions from being smoothed away.

    Failed trials (trialPoint 0) get a row of NaN, so every block keeps all its trials.

    Args:
        sn:       participant number.
        session:  day of the experiment (folder day<session>).
        method:   'time' or 'path', see :func:`time_normalise`.
        scale:    divide the force by its final level first, see :func:`scale_by_final`.
                  Done before the resampling, so with method='path' every instructed
                  finger contributes the same distance to the path.
        n_points: samples per finger of the normalised trajectory.
        cutoff:   low-pass cutoff (Hz) of the force the trajectory is cut from.
        n_ord:    filter order, as in :func:`analyse_trial`.
        fsample:  force sampling rate.

    Returns:
        (X, info): ``X`` is (trials, n_points * 5), finger-major (see
        :func:`time_normalise`), rows in block x trial order; ``info`` has one row per
        trial with its descriptors, RT and ET.
    """
    path     = os.path.join(gl.baseDir, gl.behavDir, f'day{session}')
    ch_idx   = np.array(gl.diffCols)
    n_cols   = n_points * len(gl.fingers)

    dat_path = os.path.join(path, f'efc4_{sn}.dat')
    dat      = pd.read_csv(dat_path, sep='\t')
    assert dat.subNum.unique() == sn

    chords   = util.get_trained_and_untrained(sn)
    trained  = chords[:4]

    BN = _find_blocks(path, prefix=f'efc4_{sn}')

    X    = []
    rows = []
    for bn in BN:

        dat_bn = dat[dat.BN == bn]

        mov_name = f'efc4_{sn}_{int(bn):02d}.mov'
        mov_path = os.path.join(path, mov_name)
        mov      = load_mov(mov_path)
        in_trial = (mov[:, 1] == gl.wait_exec) | (mov[:, 1] == gl.wait_exec - 1)
        mov      = mov[in_trial]

        TN = np.unique(mov[:, 0])
        assert TN.size == len(dat_bn)

        print(f'Trajectories... subj{sn}, session {session}, block {bn}, {TN.size} trials found...')

        prev_chordID = None
        for tn in TN:

            mov_tn  = mov[mov[:, 0] == tn]
            F_volts = mov_tn[:, ch_idx]
            F       = F_volts * gl.fGain

            dat_records = dat_bn[dat_bn.TN == tn].to_dict('records')
            dat_row     = dat_records[0]

            trial_dict = analyse_trial(F, dat_row['chordID'], n_ord=n_ord, fsample=fsample)

            if trial_dict['trialPoint'] == 1:
                start  = trial_dict['RT_samples']
                stop   = trial_dict['ET_samples']
                F_filt = util.lowpass_fir(F, n_ord=n_ord, cutoff=cutoff, fsample=fsample, axis=0)
                if scale:
                    F_filt = scale_by_final(F_filt, dat_row['chordID'], stop)
                x      = time_normalise(F_filt, start, stop, n_points=n_points, method=method)
            else:
                x      = np.full(n_cols, np.nan)

            X.append(x)

            is_repetition = prev_chordID is not None and prev_chordID == dat_row['chordID']
            is_trained    = str(dat_row['chordID']) in trained

            rows.append({
                'subNum'    : dat_row['subNum'],
                'session'   : session,
                'BN'        : dat_row['BN'],
                'TN'        : dat_row['TN'],
                'Repetition': 2 if is_repetition else 1,
                'chordID'   : dat_row['chordID'],
                'chord'     : 'trained' if is_trained else 'untrained',
                'trialPoint': trial_dict['trialPoint'],
                'RT'        : trial_dict['RT'],
                'ET'        : trial_dict['ET'],
            })

            prev_chordID = dat_row['chordID']

    X    = np.vstack(X)
    info = pd.DataFrame(rows)

    return X, info


def load_trajectory(sn, method='time'):
    """Read back the trajectories scripts/trajectory.py wrote for one participant.

    Args:
        sn:     participant number.
        method: 'time' or 'path', which normalisation to load.

    Returns:
        (X, info): the (trials, n_points * 5) matrix and its row descriptors.
    """
    path      = os.path.join(gl.baseDir, gl.behavDir, 'trajectory', f'subj{sn}')
    traj_name = f'force_trajectory.{method}.npy'
    traj_path = os.path.join(path, traj_name)
    info_path = os.path.join(path, 'force_trajectory.tsv')

    X    = np.load(traj_path)
    info = pd.read_csv(info_path, sep='\t')

    return X, info


def trajectory_patterns(X, info, sessions=None):
    """Trajectory patterns of one participant, laid out like the ROI betas.

    The counterpart of :func:`force_patterns` for the normalised trajectories: the
    successful trials of each chord are averaged within a block, so every block gives
    one pattern per chord, and the trajectory samples take the place of the voxels.
    Chords are relabelled 0-7 with this participant's trained chords first, and the
    conditions are ``'session,chord'`` strings, so :func:`G_matrix.calc_G` returns a
    24x24 G with the same rows in the same order as the across-session ROI Gs.

    The behavioural days are numbered by their position in ``sessions`` (4 -> 1,
    10 -> 2, 24 -> 3 for the default days), i.e. each one takes the slot of the scan
    it follows.

    Args:
        X:        (trials, n_points * 5) from :func:`load_trajectory`.
        info:     its row descriptors.
        sessions: days to keep, in order; defaults to every day in ``info``.

    Returns:
        (data, cond_vec, part_vec): ``data`` is (blocks x chords, n_points * 5),
        ``cond_vec`` the condition strings and ``part_vec`` the block numbers, made
        unique across sessions (BN restarts at 1 every day).
    """
    sessions = sorted(info.session.unique()) if sessions is None else list(sessions)
    sn       = info.subNum.iloc[0]

    keep     = (info.trialPoint == 1) & info.session.isin(sessions)
    keep     = keep.to_numpy()
    X_ok     = X[keep]
    info_ok  = info[keep].reset_index(drop=True)

    sample_cols = list(range(X.shape[1]))
    df          = pd.DataFrame(X_ok, columns=sample_cols)
    df['session'] = info_ok.session
    df['BN']      = info_ok.BN
    df['chordID'] = info_ok.chordID

    # one pattern per block x chord: the mean of its successful trials
    df = df.groupby(['session', 'BN', 'chordID'], as_index=False)[sample_cols].mean()

    data = df[sample_cols].to_numpy()

    chords   = util.get_trained_and_untrained(sn)
    chords   = np.asarray(chords, dtype=int)
    slot_of  = {chord: i for i, chord in enumerate(chords)}
    index_of = {session: i + 1 for i, session in enumerate(sessions)}

    sess_idx = df.session.map(index_of)
    slot     = df.chordID.astype(int).map(slot_of)
    cond_vec = util.make_cond_vec(sess_idx, slot)
    part_vec = sess_idx * 100 + df.BN
    part_vec = part_vec.to_numpy()

    return data, cond_vec, part_vec


def trajectory_long(X, info, success_only=True):
    """Trajectory matrix -> long table, one row per trial x finger x time point.

    Args:
        X:            (trials, n_points * 5) from :func:`session_trajectories`,
                      finger-major.
        info:         its row descriptors.
        success_only: drop the failed trials (their rows are NaN anyway).

    Returns:
        DataFrame with the columns of ``info`` plus ``finger``, ``time`` (0-1,
        fraction of the movement), ``sample`` (column of ``X``: position in the
        finger-concatenated vector) and ``force``.
    """
    n_trials  = X.shape[0]
    n_fingers = len(gl.fingers)
    n_points  = X.shape[1] // n_fingers

    X_3d      = X.reshape(n_trials, n_fingers, n_points)          # trial x finger x time
    force     = X_3d.reshape(-1)

    t_axis    = np.linspace(0, 1, n_points)
    trial_idx = np.repeat(np.arange(n_trials), n_fingers * n_points)
    finger_tr = np.repeat(gl.fingers, n_points)                    # finger labels of one trial
    finger    = np.tile(finger_tr, n_trials)
    time      = np.tile(t_axis, n_trials * n_fingers)
    sample_tr = np.arange(n_fingers * n_points)                    # column of X, i.e. position in the concatenated vector
    sample    = np.tile(sample_tr, n_trials)

    df = info.iloc[trial_idx].reset_index(drop=True)
    df['finger'] = finger
    df['time']   = time
    df['sample'] = sample
    df['force']  = force

    if success_only:
        df = df[df.trialPoint == 1].reset_index(drop=True)

    return df


def _first_crossing(y, t_axis, level):
    """First time at which y reaches level, linearly interpolated between samples."""
    above = np.flatnonzero(y >= level)
    k     = above[0]
    if k == 0:
        return t_axis[0]

    frac = (level - y[k - 1]) / (y[k] - y[k - 1])
    dt   = t_axis[k] - t_axis[k - 1]

    return t_axis[k - 1] + frac * dt


def crossing_times(X, info, level=0.5):
    """When each instructed finger reaches a fraction of its final force, trial by trial.

    Needs trajectories scaled by :func:`scale_by_final`, where every instructed finger
    ends at +-1. The crossing is taken in the finger's own direction (the sign of its
    final force), so a brief move the wrong way does not count.

    The order of the crossings cannot be changed by any speed-up, uniform or not, since
    both normalisations are monotone re-mappings of the trial's time: the ranks are the
    same for the 'time' and 'path' matrices, only the spacing differs. Uninstructed
    fingers have no final level to reach and are left NaN.

    Args:
        X:     (trials, n_points * 5), finger-major, scaled.
        info:  its row descriptors.
        level: fraction of the final force that defines the crossing.

    Returns:
        One row per successful trial: the columns of ``info``; ``t_<finger>``, the
        crossing time (0-1 along the normalised axis); ``rank_<finger>``, its rank among
        the instructed fingers (1 = first, ties averaged); ``spread`` and ``range``, the
        SD and range of the instructed fingers' crossing times (0 = all together).
    """
    n_fingers = len(gl.fingers)
    n_points  = X.shape[1] // n_fingers
    t_axis    = np.linspace(0, 1, n_points)

    rows = []
    for i in range(X.shape[0]):

        row_info = info.iloc[i].to_dict()
        if row_info['trialPoint'] != 1:
            continue

        x          = X[i].reshape(n_fingers, n_points)
        digits     = list(str(row_info['chordID']))
        instructed = np.array([d != '9' for d in digits])

        times = np.full(n_fingers, np.nan)
        for f in np.flatnonzero(instructed):
            direction = np.sign(x[f, -1])                      # +1 extension, -1 flexion: ends at +-1
            y         = x[f] * direction
            times[f]  = _first_crossing(y, t_axis, level)

        t_instr = times[instructed]
        ranks   = np.full(n_fingers, np.nan)
        ranks[instructed] = rankdata(t_instr)

        row = dict(row_info)
        for f, finger in enumerate(gl.fingers):
            row[f't_{finger}']    = times[f]
            row[f'rank_{finger}'] = ranks[f]
        row['spread'] = t_instr.std()
        row['range']  = t_instr.max() - t_instr.min()
        rows.append(row)

    return pd.DataFrame(rows)


def kendall_w(ranks):
    """Kendall's coefficient of concordance of (raters, items) ranks.

    1 when every trial ranks the fingers the same way, ~0 when the order changes at
    random from trial to trial. No tie correction.
    """
    m, n  = ranks.shape
    R     = ranks.sum(axis=0)
    S     = ((R - R.mean()) ** 2).sum()
    W     = 12 * S / (m ** 2 * (n ** 3 - n))
    return W


def kendall_w_null(ranks, n_perm=1000, rng=None):
    """Mean Kendall's W when the ranks are shuffled within each trial.

    The chance level of :func:`kendall_w` for this number of trials (about 1/m with
    m trials, so it differs between cells with different numbers of successful trials).
    """
    rng      = np.random.default_rng(rng)
    stacked  = np.broadcast_to(ranks, (n_perm, *ranks.shape))
    shuffled = rng.permuted(stacked, axis=2)                    # independent shuffle of every trial

    W = [kendall_w(r) for r in shuffled]
    return np.mean(W)


def _mean_ranks(df, rank_cols):
    """Mean rank of each finger across the trials of df (NaN if df is empty)."""
    ranks = df[rank_cols].to_numpy()
    if ranks.shape[0] == 0:
        return np.full(len(rank_cols), np.nan)
    return ranks.mean(axis=0)


def _tau(a, b):
    """Kendall's tau between two mean-rank vectors, NaN when either is missing or constant."""
    if np.isnan(a).any() or np.isnan(b).any():
        return np.nan
    res = kendalltau(a, b)
    return res.statistic


def _mean_valid(values):
    """Mean of the non-NaN values, NaN if there are none."""
    values = np.asarray(values, dtype=float)
    valid  = values[~np.isnan(values)]
    if valid.size == 0:
        return np.nan
    return valid.mean()


def order_within_session(cross, n_perm=1000, seed=0):
    """Finger order consistency within each participant x chord x session.

    Args:
        cross:  the table from :func:`crossing_times` (may hold several participants,
                and a ``method`` column).
        n_perm: permutations for the chance level of W.
        seed:   seed of the permutations.

    Returns:
        One row per participant (x method) x chord x session: ``W`` (agreement of the
        trials on the order), ``W_null`` (its chance level), ``W_excess`` (W - W_null),
        ``tau_split`` (Kendall's tau between the mean ranks of odd and even blocks),
        ``spread`` and ``range`` (mean over trials) and ``n_trials``.
    """
    rng  = np.random.default_rng(seed)
    keys = [k for k in ['subNum', 'method', 'chord', 'chordID', 'session'] if k in cross.columns]

    rows = []
    for key, df in cross.groupby(keys, observed=True):

        digits    = list(str(df['chordID'].iloc[0]))
        rank_cols = [f'rank_{finger}' for finger, d in zip(gl.fingers, digits) if d != '9']
        ranks     = df[rank_cols].to_numpy()

        odd       = df[df.BN % 2 == 1]
        even      = df[df.BN % 2 == 0]
        ranks_odd = _mean_ranks(odd, rank_cols)
        ranks_evn = _mean_ranks(even, rank_cols)

        W      = kendall_w(ranks)
        W_null = kendall_w_null(ranks, n_perm=n_perm, rng=rng)

        rows.append({**dict(zip(keys, key)),
                     'W'        : W,
                     'W_null'   : W_null,
                     'W_excess' : W - W_null,
                     'tau_split': _tau(ranks_odd, ranks_evn),
                     'spread'   : df['spread'].mean(),
                     'range'    : df['range'].mean(),
                     'n_trials' : len(df),
                     })

    return pd.DataFrame(rows)


def order_across_sessions(cross, sessions):
    """Whether the finger order of a chord is the same in two sessions.

    Cross-validated so that it matches the within-session reference: Kendall's tau
    between the mean ranks of the odd blocks of one session and the even blocks of the
    other (and vice versa, averaged). ``tau_ref`` is the mean split-half tau (odd vs
    even blocks) of the two sessions, i.e. the agreement to expect if the order did not
    change, computed from the same amount of data.

    Args:
        cross:    the table from :func:`crossing_times`.
        sessions: sessions to pair, in order.

    Returns:
        One row per participant (x method) x chord x session pair: ``tau``, ``tau_ref``.
    """
    keys = [k for k in ['subNum', 'method', 'chord', 'chordID'] if k in cross.columns]

    rows = []
    for key, df in cross.groupby(keys, observed=True):

        digits    = list(str(df['chordID'].iloc[0]))
        rank_cols = [f'rank_{finger}' for finger, d in zip(gl.fingers, digits) if d != '9']

        # mean ranks per session x half (odd / even blocks)
        halves = {}
        for session in sessions:
            df_s = df[df.session == session]
            odd  = df_s[df_s.BN % 2 == 1]
            even = df_s[df_s.BN % 2 == 0]
            halves[session] = (_mean_ranks(odd, rank_cols), _mean_ranks(even, rank_cols))

        for i, sess_a in enumerate(sessions):
            for sess_b in sessions[i + 1:]:
                odd_a, even_a = halves[sess_a]
                odd_b, even_b = halves[sess_b]

                tau_1   = _tau(odd_a, even_b)
                tau_2   = _tau(even_a, odd_b)
                tau     = _mean_valid([tau_1, tau_2])

                split_a = _tau(odd_a, even_a)
                split_b = _tau(odd_b, even_b)
                tau_ref = _mean_valid([split_a, split_b])

                rows.append({**dict(zip(keys, key)),
                             'sess_pair': f'{sess_a}-{sess_b}',
                             'tau'      : tau,
                             'tau_ref'  : tau_ref,
                             })

    return pd.DataFrame(rows)


def crossing_means(cross):
    """Mean crossing time of each instructed finger, per participant x chord x session.

    Long format, ready for a per-chord plot with the fingers as hue: shows which
    fingers move earlier or later from one session to the next, i.e. how the order
    changes (fingers converging, one finger overtaking another).

    Args:
        cross: the table from :func:`crossing_times` (several participants, and a
               ``method`` column, allowed).

    Returns:
        One row per participant (x method) x chordID x session x instructed finger:
        ``chord`` (trained/untrained), ``finger`` and ``t``, the mean crossing time.
    """
    keys   = [k for k in ['subNum', 'method', 'chord', 'chordID', 'session'] if k in cross.columns]
    t_cols = [f't_{finger}' for finger in gl.fingers]

    long = cross.melt(id_vars=keys, value_vars=t_cols, var_name='finger', value_name='t')
    long = long.dropna(subset=['t'])                                    # uninstructed fingers
    long['finger'] = long['finger'].str.removeprefix('t_')

    means = long.groupby(keys + ['finger'], as_index=False)['t'].mean()
    return means


# phases of the movement, in the order they happen
PHASES = ['lead-in', 'span', 'tail']


def movement_phases(cross, ref_session=4):
    """Split each trial's movement into lead-in, finger span and tail, in ms.

    Only meaningful for the 'time' normalisation, where the crossing times are fractions
    of the movement time (RT to ET); 'path' rows are ignored. Per trial:

      - ``lead-in``: RT (first finger leaves the baseline) to the first finger at the
        crossing level;
      - ``span``: first to last finger at the crossing level (the sequence itself);
      - ``tail``: last finger at the crossing level to ET (all fingers on target);
      - ``movement``: the whole RT to ET.

    If practice only compressed the chord, every phase would shrink by the same factor:
    ``relative`` (the duration divided by the participant's value on ``ref_session``)
    would be the same for all phases.

    Args:
        cross:       the table from :func:`crossing_times`.
        ref_session: session the durations are expressed relative to.

    Returns:
        One row per participant x chord set x session x phase: ``duration`` (median
        over trials, ms) and ``relative``.
    """
    if 'method' in cross.columns:
        cross = cross[cross.method == 'time']

    t_cols = [f't_{finger}' for finger in gl.fingers]
    T      = cross[t_cols].to_numpy()
    first  = np.nanmin(T, axis=1)
    last   = np.nanmax(T, axis=1)
    ET_ms  = cross['ET'].to_numpy() * 1000

    trials = cross[['subNum', 'chord', 'session']].copy()
    trials['lead-in']  = first * ET_ms
    trials['span']     = (last - first) * ET_ms
    trials['tail']     = (1 - last) * ET_ms
    trials['movement'] = ET_ms

    phases = PHASES + ['movement']
    long   = trials.melt(id_vars=['subNum', 'chord', 'session'], value_vars=phases, var_name='phase', value_name='duration')
    median = long.groupby(['subNum', 'chord', 'session', 'phase'], as_index=False)['duration'].median()

    ref = median[median.session == ref_session]
    ref = ref.rename(columns={'duration': 'duration_ref'})
    ref = ref.drop(columns='session')

    # a reference of 0 (lead-in: the first finger is often already past the level at
    # RT, which is detected on the 5 Hz signal) has no ratio
    ref['duration_ref'] = ref['duration_ref'].where(ref['duration_ref'] > 0)

    median = median.merge(ref, on=['subNum', 'chord', 'phase'], how='left')
    median['relative'] = median['duration'] / median['duration_ref']
    median = median.drop(columns='duration_ref')
    return median


def order_between_participants(cross, n_perm=1000, seed=0):
    """Whether participants move the fingers of a chord in the same order.

    Kendall's W across participants of each participant's mean ranks, per chordID x
    session: high when everybody uses the same order, at chance when each participant
    has their own. The trained/untrained label differs between participants, so all
    participants are pooled per chordID. Uses the 'time' rows only (the ranks are the
    same in both normalisations).

    Args:
        cross:  the table from :func:`crossing_times`.
        n_perm: permutations for the chance level of W.
        seed:   seed of the permutations.

    Returns:
        One row per chordID x session: ``W``, ``W_null``, ``order`` (the instructed
        fingers sorted by their group-mean rank, first to last) and ``n_participants``.
    """
    if 'method' in cross.columns:
        cross = cross[cross.method == 'time']

    rng = np.random.default_rng(seed)

    rows = []
    for (chordID, session), df in cross.groupby(['chordID', 'session']):

        digits     = list(str(chordID))
        fingers    = [finger for finger, d in zip(gl.fingers, digits) if d != '9']
        rank_cols  = [f'rank_{finger}' for finger in fingers]

        mean_ranks = df.groupby('subNum')[rank_cols].mean()
        ranks      = rankdata(mean_ranks.to_numpy(), axis=1)            # each participant's order

        group_rank = ranks.mean(axis=0)
        sort_idx   = np.argsort(group_rank)
        order      = [fingers[i] for i in sort_idx]

        rows.append({'chordID'       : chordID,
                     'session'       : session,
                     'W'             : kendall_w(ranks),
                     'W_null'        : kendall_w_null(ranks, n_perm=n_perm, rng=rng),
                     'order'         : ' > '.join(order),
                     'n_participants': ranks.shape[0],
                     })

    return pd.DataFrame(rows)


def order_between_participants_tau(cross):
    """Whether a participant's finger order matches the other participants', cross-validated.

    The between-participant twin of :func:`order_across_sessions`. For a participant i
    and every other participant j, Kendall's tau between the mean ranks of i's odd
    blocks and j's even blocks, and of i's even and j's odd blocks (averaged), then
    averaged over j: ``tau_between``. The reference, ``tau_ref``, is i's own split-half
    tau (odd vs even blocks), computed from the same amount of data: the agreement to
    expect if everybody used i's order.

    Unlike W across participants (:func:`order_between_participants`), this separates
    participants using different orders (``tau_diff`` = ``tau_between`` - ``tau_ref``
    below 0) from each participant's order becoming noisier (``tau_ref`` dropping), and
    gives one value per participant to test. Every pair of participants enters the
    values of both, so the participants' values are not fully independent.

    Uses the 'time' rows only (the ranks are the same in both normalisations).

    Args:
        cross: the table from :func:`crossing_times`.

    Returns:
        One row per participant x chordID x session: ``chord`` (trained/untrained),
        ``tau_between``, ``tau_ref`` and ``tau_diff``.
    """
    if 'method' in cross.columns:
        cross = cross[cross.method == 'time']

    rows = []
    for (chordID, session), df in cross.groupby(['chordID', 'session']):

        digits    = list(str(chordID))
        rank_cols = [f'rank_{finger}' for finger, d in zip(gl.fingers, digits) if d != '9']

        # mean ranks per participant x half (odd / even blocks)
        halves = {}
        chord  = {}
        for sn, df_sn in df.groupby('subNum'):
            odd        = df_sn[df_sn.BN % 2 == 1]
            even       = df_sn[df_sn.BN % 2 == 0]
            halves[sn] = (_mean_ranks(odd, rank_cols), _mean_ranks(even, rank_cols))
            chord[sn]  = df_sn['chord'].iloc[0]

        for sn_i, (odd_i, even_i) in halves.items():

            tau_pairs = []
            for sn_j, (odd_j, even_j) in halves.items():
                if sn_j == sn_i:
                    continue
                tau_1 = _tau(odd_i, even_j)
                tau_2 = _tau(even_i, odd_j)
                tau_pairs.append(_mean_valid([tau_1, tau_2]))

            tau_between = _mean_valid(tau_pairs)
            tau_ref     = _tau(odd_i, even_i)

            rows.append({'subNum'     : sn_i,
                         'chord'      : chord[sn_i],
                         'chordID'    : chordID,
                         'session'    : session,
                         'tau_between': tau_between,
                         'tau_ref'    : tau_ref,
                         'tau_diff'   : tau_between - tau_ref,
                         })

    return pd.DataFrame(rows)


def analyse_session(sn, session):
    """Trial-wise metrics for one participant x session (writes efc4_<sn>_single_trial.tsv)."""

    # path to behavioural data
    path   = os.path.join(gl.baseDir, gl.behavDir, f'day{session}')

    # force channels
    ch_idx = np.array(gl.diffCols)

    # load dat file
    dat = pd.read_csv(os.path.join(path, f'efc4_{sn}.dat'), sep='\t')

    # make sure we are looking at the correct .dat file
    assert dat.subNum.unique() == sn

    # retrieve trained and untrained chords for the participant (first 4 are trained)
    trained = get_trained_and_untrained(sn)[:4]

    # blocks available on path
    BN = _find_blocks(path, prefix=f'efc4_{sn}')
    
    rows = []

    # loop through available blocks
    for bn in BN:

        # .dat file rows for block bn
        dat_bn = dat[dat.BN == bn]

        # load .mov file for block bn and select only WAIT_PLAN and WAIT_EXEC
        mov = load_mov(os.path.join(path, f'efc4_{sn}_{int(bn):02d}.mov'))
        mov = mov[(mov[:, 1] == gl.wait_exec) | (mov[:, 1] == gl.wait_exec - 1)]

        # trials available in .mov file
        TN  = np.unique(mov[:, 0])

        # check that .dat and .mov file have the same number of trials
        assert TN.size == len(dat_bn)

        print(f'Processing... subj{sn}, session{session}, block {bn}, {TN.size} trials found...')

        # loop through trials
        prev_chordID = None
        for tn in TN:

            # finger forces for trial tn
            F = mov[mov[:, 0] == tn][:, ch_idx] * gl.fGain

            # .dat file row for trial tn (made a dictionary for convenience)
            dat_row = dat_bn[dat_bn.TN == tn].to_dict('records')[0]

            # calc performance metrics for a single trial
            trial_dict = analyse_trial(F, dat_row['chordID'])

            print(f"subj{sn}, session {session}, block {bn}, ntrial {tn + 1}, ET {trial_dict['ET']:.2f}s, trialPoint {trial_dict['trialPoint']}")

            row = {
                'subNum'      : dat_row['subNum'],
                'BN'          : dat_row['BN'],
                'Repetition'  : 2 if (prev_chordID is not None and prev_chordID == dat_row['chordID']) else 1,
                'TN'          : dat_row['TN'],
                'trialPoint'  : trial_dict['trialPoint'],
                'RT'          : trial_dict['RT'],
                'ET'          : trial_dict['ET'],
                'MD'          : trial_dict['MD'],
                'chordID'     : dat_row['chordID'],
                'chord'       : 'trained' if str(dat_row['chordID']) in trained else 'untrained',
                'session'     : dat_row['day'],
                'session_type': dat_row['session'],
                'week'        : dat_row['week'],
            }
            for i, f in enumerate(gl.fingers):
                row[f'{f}_raw'] = trial_dict['F_avg'][i]
                row[f'{f}_abs'] = trial_dict['F_abs_avg'][i]
                row[f'{f}_der'] = trial_dict['F_der_abs_avg'][i]

            rows.append(row)

            prev_chordID = dat_row['chordID']

    single_trial_metrics = pd.DataFrame(rows)
    single_trial_metrics.to_csv(os.path.join(path, f'efc4_{sn}_single_trial.tsv'), sep='\t', index=False)


def load(fname, id_cols):
    """Read one summary table back, restoring the identifier columns as categories.

    The cast is what `concatenate_sessions` applies, so a step gets the same
    dtypes whether it is run on its own or right after the step that wrote its
    input.
    """
    df = pd.read_csv(os.path.join(gl.baseDir, gl.behavDir, fname), sep='\t')
    cat_cols = [c for c in id_cols if c in df.columns]
    return df.astype({c: 'category' for c in cat_cols})


def concatenate_sessions(n_sessions, id_cols):
    """Concatenate single-session dataframes (STTSV -> TRIAL)."""
    path = os.path.join(gl.baseDir, gl.behavDir)

    # concatenate
    trials = []
    for sn in gl.participants:
        for session in range(1, n_sessions + 1):
            print(f'doing participant {sn}, session {session}')
            trials.append(pd.read_csv(os.path.join(path, f'day{session}', f'efc4_{sn}_single_trial.tsv'), sep='\t'))
    trial = pd.concat(trials)

    cat_cols = [c for c in id_cols if c in trial.columns]
    trial = trial.astype({c: 'category' for c in cat_cols})
    return trial[cat_cols + [c for c in trial.columns if c not in cat_cols]]


def group_trials_by(trial, by):
    """Average trials within each cell of `by`.

    Every measure is averaged over successful trials only, except `trialPoint`,
    which is averaged over all trials and is therefore the success rate.
    """
    success = trial[trial.trialPoint == 1].groupby(by, observed=True).mean(numeric_only=True).reset_index()
    rate = trial.groupby(by, observed=True)[['trialPoint']].mean().reset_index()
    return success.drop(columns='trialPoint').merge(rate, on=by)


def force_wide_to_long(force_wide, id_cols, force_cols):
    """Stack the per-finger force columns into one row per trial x finger (FWIDE -> FLONG).

    `force_cols` maps each measure to its per-finger columns. The measures are
    melted separately and pasted back together column-wise: each melt stacks the
    fingers in the same order, so the rows stay aligned. `finger` is named after
    the first measure melted (`thumb_abs`, ...).
    """
    force_long = None
    for measure, cols in force_cols.items():
        value_name = f'force_{measure}'
        melted = force_wide.melt(id_vars=id_cols + ['trialPoint'], value_vars=cols,
                                 var_name='finger', value_name=value_name)
        if force_long is None:
            force_long = melted
        else:
            force_long[value_name] = melted[value_name].to_numpy()
    return force_long

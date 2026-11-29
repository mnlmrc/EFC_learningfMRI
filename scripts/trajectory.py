import argparse
import inspect
import os

import numpy as np
import pandas as pd
import EFC_learningfMRI.globals as gl
import EFC_learningfMRI.behaviour as behaviour
import EFC_learningfMRI.G_matrix as G_matrix

# Days whose trials are normalised: the behavioural sessions right after each scan.
SESSIONS = (4, 10, 24)

# Samples per finger of the normalised trajectory (5 fingers -> 500 columns).
N_POINTS = 100

# Low-pass cutoff (Hz) of the force the trajectory is cut from.
CUTOFF = 15

# One folder per participant, filled with {sn}.
PATH_SAVE = os.path.join(gl.baseDir, gl.behavDir, 'trajectory', 'subj{sn}')

TRAJ = 'force_trajectory.{method}.npy'
INFO = 'force_trajectory.tsv'

# Across-session G of the trajectories, one per participant x method, next to the force Gs.
PATH_G = os.path.join(gl.baseDir, gl.geomDir, 'subj{sn}')
G_TRAJ = 'G_obs.across_session.trajectory.{method}.npy'

# Finger-order tables, all participants together.
PATH_ORDER    = os.path.join(gl.baseDir, gl.behavDir, 'trajectory')
ORDER_TRIAL   = 'order.trial.tsv'
ORDER_SESSION = 'order.session.tsv'
ORDER_PAIR    = 'order.sess_pair.tsv'
ORDER_BETWEEN = 'order.between.tsv'

# Fraction of the final force at which a finger counts as having moved.
LEVEL = 0.5


def _force_trajectory(sns, sessions, method, scale, n_points, cutoff):
    """Normalise every trial of each participant and save one matrix per participant.

    Writes, per participant:
      - ``TRAJ``: (48 trials x n blocks x n sessions, n_points * 5), rows in
        session x block x trial order, columns finger-major (thumb first). Failed trials
        are NaN rows.
      - ``INFO``: the descriptors of each row (session, BN, TN, chordID, chord,
        Repetition, trialPoint, RT, ET). The same for every method.
    """
    for sn in sns:

        X_sess    = []
        info_sess = []
        for session in sessions:
            X, info = behaviour.session_trajectories(sn, session, method=method, scale=scale, n_points=n_points, cutoff=cutoff)
            X_sess.append(X)
            info_sess.append(info)

        X_all    = np.vstack(X_sess)
        info_all = pd.concat(info_sess, ignore_index=True)

        save_path = PATH_SAVE.format(sn=sn)
        os.makedirs(save_path, exist_ok=True)

        traj_name = TRAJ.format(method=method)
        traj_path = os.path.join(save_path, traj_name)
        info_path = os.path.join(save_path, INFO)
        np.save(traj_path, X_all)
        info_all.to_csv(info_path, sep='\t', index=False)

        print(f'subj{sn}: saved {X_all.shape[0]} trials x {X_all.shape[1]} samples to {traj_path}')


def force_trajectory_time(sns=gl.participants, sessions=SESSIONS, scale=True, n_points=N_POINTS, cutoff=CUTOFF):
    """TRAJ (time) / INFO: each trial's movement (RT to ET) resampled on a 0-1 time axis.

    The same linear warp for all fingers, so it removes a uniform speed-up only: if
    practice just compresses the chord in time, the trajectory is the same on every
    session. With ``scale`` the force is first divided by its final level
    (:func:`behaviour.scale_by_final`).
    """
    _force_trajectory(sns, sessions, 'time', scale, n_points, cutoff)


def force_trajectory_path(sns=gl.participants, sessions=SESSIONS, scale=True, n_points=N_POINTS, cutoff=CUTOFF):
    """TRAJ (path) / INFO: each trial's movement resampled at equal distances along its path.

    Removes any change in speed, uniform or not, and keeps only the geometry of the
    path the five forces trace: a different path means a different coordination
    pattern, not a different timing. With ``scale`` the force is first divided by its
    final level, so every instructed finger contributes the same distance.
    """
    _force_trajectory(sns, sessions, 'path', scale, n_points, cutoff)


def calc_G_trajectory(sns=gl.participants, sessions=SESSIONS, methods=('time', 'path')):
    """G_TRAJ: cross-validated 24x24 G of the trajectories, one per participant x method.

    Reads the matrices written by the two force_trajectory steps. The successful trials
    of each chord are averaged within a block (:func:`behaviour.trajectory_patterns`),
    blocks are the partitions, and the 500 trajectory samples take the place of the
    voxels. Conditions are session-major with the trained chords first in every session
    (8 chords x 3 sessions), the layout of the across-session ROI Gs.

    No fixed effect: removing each block's mean pattern would also remove any change
    shared by all chords of a session (e.g. every chord becoming more simultaneous),
    which is part of what this G is meant to show.
    """
    for method in methods:
        for sn in sns:

            print(f'trajectory {method}, doing participant {sn}...')

            X, info = behaviour.load_trajectory(sn, method=method)

            data, cond_vec, part_vec = behaviour.trajectory_patterns(X, info, sessions=sessions)

            G = G_matrix.calc_G(data, cond_vec, part_vec, fixed_effect=False)

            save_path = PATH_G.format(sn=sn)
            os.makedirs(save_path, exist_ok=True)

            G_name = G_TRAJ.format(method=method)
            G_path = os.path.join(save_path, G_name)
            np.save(G_path, G)


def trajectory_order(sns=gl.participants, sessions=SESSIONS, methods=('time', 'path'), level=LEVEL):
    """ORDER_TRIAL / ORDER_SESSION / ORDER_PAIR: the order in which the instructed fingers move.

    Reads the scaled matrices written by the two force_trajectory steps. For every
    successful trial, the time at which each instructed finger reaches ``level`` of its
    final force gives the fingers' order (ranks) and how spread out they are in time
    (:func:`behaviour.crossing_times`). The ranks are the same in the 'time' and 'path'
    matrices -- no speed-up can change the order -- only the spread differs.

    Writes, to PATH_ORDER, all participants together:
      - ``ORDER_TRIAL``: one row per trial (crossing time, rank of each finger, spread).
      - ``ORDER_SESSION``: one row per participant x method x chord x session: Kendall's
        W of the trials, its chance level, the split-half tau and the mean spread
        (:func:`behaviour.order_within_session`).
      - ``ORDER_PAIR``: one row per participant x method x chord x session pair: the
        cross-validated tau between the two sessions' orders and its within-session
        reference (:func:`behaviour.order_across_sessions`).
    """
    cross_all = []
    for method in methods:
        for sn in sns:

            print(f'finger order {method}, doing participant {sn}...')

            X, info = behaviour.load_trajectory(sn, method=method)
            in_sess = info.session.isin(sessions).to_numpy()
            X       = X[in_sess]
            info    = info[in_sess].reset_index(drop=True)

            cross = behaviour.crossing_times(X, info, level=level)
            cross['method'] = method
            cross_all.append(cross)

    cross_all = pd.concat(cross_all, ignore_index=True)
    within    = behaviour.order_within_session(cross_all)
    across    = behaviour.order_across_sessions(cross_all, sessions=list(sessions))

    os.makedirs(PATH_ORDER, exist_ok=True)

    trial_path   = os.path.join(PATH_ORDER, ORDER_TRIAL)
    session_path = os.path.join(PATH_ORDER, ORDER_SESSION)
    pair_path    = os.path.join(PATH_ORDER, ORDER_PAIR)
    cross_all.to_csv(trial_path, sep='\t', index=False)
    within.to_csv(session_path, sep='\t', index=False)
    across.to_csv(pair_path, sep='\t', index=False)


def trajectory_order_between(sns=gl.participants, sessions=SESSIONS):
    """ORDER_BETWEEN: whether each participant's finger order matches the other participants'.

    Reads ORDER_TRIAL (written by trajectory_order), so it does not recompute the
    crossing times. Cross-validated Kendall's tau between a participant's order and
    every other participant's, against the participant's own split-half tau
    (:func:`behaviour.order_between_participants_tau`). One row per participant x chord
    x session; 'time' rows only, since the ranks are the same in both normalisations.
    """
    trial_path = os.path.join(PATH_ORDER, ORDER_TRIAL)
    cross      = pd.read_csv(trial_path, sep='\t')

    keep  = cross.subNum.isin(sns) & cross.session.isin(sessions)
    cross = cross[keep]

    between = behaviour.order_between_participants_tau(cross)

    between_path = os.path.join(PATH_ORDER, ORDER_BETWEEN)
    between.to_csv(between_path, sep='\t', index=False)

    print(f'saved {len(between)} rows to {between_path}')


# Step name -> function.
FUNC = {
    'force_trajectory_time'   : force_trajectory_time,
    'force_trajectory_path'   : force_trajectory_path,
    'calc_G_trajectory'       : calc_G_trajectory,
    'trajectory_order'        : trajectory_order,
    'trajectory_order_between': trajectory_order_between,
}


def main(what, **kwargs):
    """Run one step, forwarding only the kwargs it takes."""
    if what is not None:
        func     = FUNC[what]                                       # select function
        accepted = inspect.signature(func).parameters               # find what parameters are acceptable
        func(**{k: v for k, v in kwargs.items() if k in accepted})  # run the function


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Time- and path-length-normalised force trajectories of every trial.')
    parser.add_argument('--what', default=None, choices=list(FUNC), help='which step to run (default: all)')
    parser.add_argument('--sns', nargs='+', type=int, default=gl.participants, help='participant numbers (default: all participants)')
    parser.add_argument('--sessions', nargs='+', type=int, default=list(SESSIONS), help=f'days of the experiment (default: {SESSIONS})')
    parser.add_argument('--no_scale', dest='scale', action='store_false', help='keep the force in N instead of dividing it by its final level')
    parser.add_argument('--n_points', type=int, default=N_POINTS, help=f'samples per finger (default: {N_POINTS})')
    parser.add_argument('--cutoff', type=float, default=CUTOFF, help=f'low-pass cutoff in Hz of the trajectory force (default: {CUTOFF})')
    parser.add_argument('--level', type=float, default=LEVEL, help=f'fraction of the final force defining when a finger moved, trajectory_order only (default: {LEVEL})')
    args = parser.parse_args()

    kwargs = {k: v for k, v in vars(args).items() if k != 'what' and v is not None}
    main(args.what, **kwargs)

    if args.what is None:
        main('force_trajectory_time', **kwargs)
        main('force_trajectory_path', **kwargs)
        main('calc_G_trajectory',     **kwargs)
        main('trajectory_order',      **kwargs)
        main('trajectory_order_between', **kwargs)

#!/usr/bin/env python3
"""Render track, speed, tracking and actuator diagnostics from a saved lap."""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from .track import Track, ROOT, file_hash

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})

def load(name):
    folder = ROOT / 'results' / name
    summary = json.loads((folder / 'summary.json').read_text())
    track = Track(name, vmax=summary.get('max_speed_target_mps', 12.))
    if 'safe_line_sha256' in summary and file_hash(folder / 'safe_line.csv') != summary['safe_line_sha256']:
        raise ValueError('Safe line changed since this lap; rerun the simulation before plotting')
    track_file = ROOT / 'vendor/racetrack-database/tracks' / f'{name}.csv'
    if 'track_data_sha256' in summary and file_hash(track_file) != summary['track_data_sha256']:
        raise ValueError('Track data changed since this lap; rerun the simulation before plotting')
    data = np.atleast_1d(np.genfromtxt(folder / 'lap.csv', delimiter=',', names=True))
    if len(data) < 2:
        raise ValueError('A replay or plot requires at least two logged samples')
    return track, data, summary, folder

def draw_track(ax, track):
    for edge in (track.left, track.right):
        edge = np.vstack((edge, edge[0]))
        ax.plot(edge[:, 0], edge[:, 1], color='#64748b', lw=.7)
    ax.set_aspect('equal')
    ax.set_xlabel('East / x (m)'); ax.set_ylabel('North / y (m)')

def plot(name):
    track, data, summary, folder = load(name)
    fig = plt.figure(figsize=(15, 9), facecolor='#f8fafc')
    gs = fig.add_gridspec(4, 2, width_ratios=[1.1, 1], left=.07, right=.98, bottom=.08, top=.86, hspace=.32, wspace=.30)
    ax = fig.add_subplot(gs[:, 0])
    draw_track(ax, track)
    points = np.column_stack((data['x'], data['y']))
    line = LineCollection(np.stack((points[:-1], points[1:]), axis=1), cmap='viridis', linewidth=2.2)
    line.set_array(data['vx'][:-1]); line.set_clim(0, 1.05 * max(data['vx'].max(), data['target_mps'].max()))
    ax.add_collection(line)
    fig.colorbar(line, ax=ax, shrink=.55, label='Actual speed (m/s)')
    ax.plot(points[0, 0], points[0, 1], 'o', color='#ef4444', ms=6, label='Start / finish')
    ax.legend(loc='best'); ax.set_title('Track boundaries and simulated path', loc='left')
    s = data['distance_m']
    axes = [fig.add_subplot(gs[i, 1]) for i in range(4)]
    axes[0].plot(s, data['target_mps'], '--', color='#94a3b8', label='Target')
    axes[0].plot(s, data['vx'], color='#0d9488', label='Actual')
    axes[0].set_ylabel('Speed (m/s)'); axes[0].legend(ncol=2)
    axes[1].plot(s, data['original_deviation_m'], color='#94a3b8', label='Original racing line')
    axes[1].plot(s, data['deviation_m'], color='#7c3aed', label='Safe target line')
    axes[1].legend(ncol=2, fontsize=8)
    axes[1].set_ylabel('Line deviation (m)')
    axes[2].plot(s, np.degrees(data['steering_rad']), '--', color='#94a3b8', label='Command')
    axes[2].plot(s, np.degrees(data['steer_actual']), color='#2563eb', label='Actual')
    axes[2].set_ylabel('Steering (deg)'); axes[2].legend(ncol=2)
    axes[3].plot(s, data['torque_Nm'], color='#d97706', label='Drive (rear axle)')
    axes[3].plot(s, data['brake_per_wheel_Nm'], color='#dc2626', label='Brake (each wheel)')
    axes[3].set_ylabel('Torque (Nm)'); axes[3].legend(ncol=2, fontsize=8)
    axes[3].set_xlabel('Progress along racing line (m)')
    for axis in axes:
        axis.grid(alpha=.18); axis.set_xlim(0, track.length)
    fig.suptitle(f"{name} | Open Car Dynamics\n{summary['status'].upper()} · {summary['lap_time_s']:.2f} s · max target deviation {summary['max_deviation_m']:.2f} m", fontsize=18, fontweight='bold', y=.975)
    fig.savefig(folder / 'lap.png', dpi=160)
    plt.close(fig)
    print(folder / 'lap.png')

def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--track', default='Shanghai')
    plot(p.parse_args().track)

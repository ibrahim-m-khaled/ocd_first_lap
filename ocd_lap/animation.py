#!/usr/bin/env python3
"""Create a 45-second MP4 replay, with a map and a close-up of the car."""
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Polygon
from .plotting import load, draw_track

def animate(name, seconds=45):
    if not isinstance(seconds, int) or seconds <= 0:
        raise ValueError('Replay duration must be a positive whole number of seconds')
    track, data, summary, folder = load(name)
    fig = plt.figure(figsize=(12, 7), facecolor='#f8fafc')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1], left=.07, right=.97, bottom=.13, top=.80, wspace=.25)
    overview = fig.add_subplot(gs[0, 0]); close = fig.add_subplot(gs[0, 1])
    draw_track(overview, track); draw_track(close, track)
    overview.set_title('Full circuit'); close.set_title('Car and track · close-up')
    overview.plot(track.path[:, 1], track.path[:, 2], ':', color='#cbd5e1', lw=.7)
    close.plot(track.path[:, 1], track.path[:, 2], ':', color='#cbd5e1', lw=.7)
    marker, = overview.plot([], [], 'o', color='#ef4444', markersize=7)
    trail, = overview.plot([], [], color='#0d9488', lw=2)
    trail_close, = close.plot([], [], color='#0d9488', lw=2)
    body = Polygon(np.zeros((4, 2)), closed=True, color='#ef4444', zorder=5)
    close.add_patch(body)
    heading, = close.plot([], [], color='#111827', lw=2, zorder=6)
    fig.suptitle(f'{name.upper()}  /  FIRST LAP\nOpen Car Dynamics · scripted pure pursuit · no RL', x=.07, ha='left', y=.97, fontsize=19, fontweight='bold')
    readout = fig.text(.07, .84, '', fontsize=13, family='monospace')
    fig.text(.07, .035, f"Recorded simulation · {summary['status']} · {summary['lap_time_s']:.2f} s simulated in {seconds} s playback", color='#475569')
    times = np.linspace(0, data['time_s'][-1], int(seconds * 24))
    indices = np.minimum(np.searchsorted(data['time_s'], times), len(data)-1)
    def update(frame):
        i = indices[frame]; d = data[i]
        j = max(0, i - 350)
        marker.set_data([d['x']], [d['y']])
        trail.set_data(data['x'][j:i+1], data['y'][j:i+1])
        trail_close.set_data(data['x'][j:i+1], data['y'][j:i+1])
        c, s = np.cos(d['yaw']), np.sin(d['yaw'])
        corners = np.array([[2.224, 1.], [2.224, -1.], [-1.976, -1.], [-1.976, 1.]])
        body.set_xy(corners @ np.array([[c, s], [-s, c]]) + [d['x'], d['y']])
        heading.set_data([d['x'], d['x']+3*c], [d['y'], d['y']+3*s])
        close.set_xlim(d['x']-35, d['x']+35); close.set_ylim(d['y']-35, d['y']+35)
        readout.set_text(f"{d['time_s']:6.1f} s   |   {d['vx']:4.1f} m/s   |   steering {np.degrees(d['steer_actual']):+5.1f}°   |   {min(100,100*d['distance_m']/track.length):5.1f}%")
        return marker, trail, trail_close, body, heading, readout
    anim = FuncAnimation(fig, update, frames=len(times), interval=1000/24, blit=False)
    anim.save(folder / 'replay.mp4', writer=FFMpegWriter(fps=24, codec='libx264', bitrate=2500,
              extra_args=['-pix_fmt', 'yuv420p', '-movflags', '+faststart']))
    update(len(times)//2); fig.savefig(folder / 'replay_preview.png', dpi=120)
    plt.close(fig)
    print(folder / 'replay.mp4')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--track', default='Shanghai'); p.add_argument('--seconds', type=int, default=45)
    a = p.parse_args(); animate(a.track, a.seconds)

"""Export a saved thesis MPC run as an MP4 for a presentation."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from contourpy import contour_generator
import matplotlib
import numpy as np

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, ScalarFormatter
from matplotlib.transforms import Affine2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "grafici"))

from mpc_utils import LABELS, PALETTE, _frame_brt_slices, _rectangle, load_run
from plot_utils import set_style


RUNS = ("multi_space", "multi_time", "multi_all", "mixed", "Union", "mixed_vs_union")
DEFAULT_RUN = "mixed_vs_union"
DEFAULT_SPEED = 1.5
DEFAULT_VALUE_PANEL = True
VIDEO_SIZE = (1920, 824)
VALUE_VIDEO_SIZE = (2440, VIDEO_SIZE[1])
DPI = 160
VIEW_BEHIND, VIEW_AHEAD = 10.0, 25.0
VALUE_VIEW_AHEAD = VIEW_AHEAD - 5.0
ROAD_BOTTOM, ROAD_TOP = -2.0, 6.0
BRT_GRID = (241, 161)
BRT_SMOOTHING = 0.5
UNION_COLOR = "#111111"
GHOST_ALPHA = 0.35


def contour_paths(run, frame_ids, brt_dir, *, include_union=False, include_individual=True):
    """Reuse the thesis slice interpolation and retain only the zero lines."""
    paths = {}
    union_slices = {}
    for metric in run.metrics:
        slices = _frame_brt_slices(
            run, frame_ids, (metric,), brt_dir, BRT_SMOOTHING, BRT_GRID,
            include_constant_sign=include_union,
        )
        for (index, _), (xx, yy, values) in slices.items():
            if include_individual and values.min() < 0 < values.max():
                contours = contour_generator(x=xx[0], y=yy[:, 0], z=values)
                paths[index, metric] = contours.lines(0.0)
            if include_union:
                if index not in union_slices:
                    union_slices[index] = (xx, yy, values.copy())
                else:
                    ux, uy, minimum = union_slices[index]
                    if not (np.array_equal(xx, ux) and np.array_equal(yy, uy)):
                        raise ValueError("Union richiede griglie XY coincidenti.")
                    np.minimum(minimum, values, out=minimum)
        del slices

    # Union of unsafe sublevel sets: {min_i V_i <= 0}.
    # Include constant-sign slices: a fully unsafe slice can cover all the others.
    for index, (xx, yy, minimum) in union_slices.items():
        if minimum.min() < 0 < minimum.max():
            contours = contour_generator(x=xx[0], y=yy[:, 0], z=minimum)
            paths[index, "Union"] = contours.lines(0.0)
    return paths


def value_panel(fig, road_ax, run):
    """Draw the thesis value plot, aligned to the two road edges."""
    road_ax.apply_aspect()
    bounds = road_ax.get_position()
    limits = road_ax.transData.transform([(0, ROAD_BOTTOM), (0, ROAD_TOP)])
    bottom, top = fig.transFigure.inverted().transform(limits)[:, 1]
    left = bounds.x1 + 155 / VALUE_VIDEO_SIZE[0]
    ax = fig.add_axes((left, bottom, 0.973 - left, top - bottom))

    times = run.input_time
    values = np.where(run.hj["active"][:, 0, :], run.hj["V"], np.nan)
    values[~np.isfinite(values)] = np.nan
    sampled_times = times[np.isfinite(values).any(axis=1)]
    if sampled_times.size > 1:
        time_limits = (sampled_times[0], sampled_times[-1])
    elif sampled_times.size == 1:
        time_limits = (sampled_times[0] - run.dt / 2, sampled_times[0] + run.dt / 2)
    else:
        time_limits = (run.time[0], run.time[-1])
    normalize = run.name == "multi_all"
    if normalize:
        # Same per-metric maximum as multimetric.ipynb, fixed across all frames.
        for column, metric in enumerate(run.metrics):
            curve = values[:, column]
            finite = curve[np.isfinite(curve)]
            if finite.size:
                maximum = finite.max()
                if maximum == 0:
                    raise ValueError(f"{metric}: massimo nullo, normalizzazione non definita.")
                values[:, column] = curve / maximum

    lines = [
        ax.plot(times, values[:, column], color=PALETTE[metric])[0]
        for column, metric in enumerate(run.metrics)
    ]
    ax.axhline(0, color="black", linestyle="--", linewidth=0.9)
    ax.set(
        xlim=time_limits,
        xlabel=r"$t\ [\mathrm{s}]$",
        ylabel=r"$V\,/\,V_{\max}$" if normalize else r"$V$",
    )
    ax.autoscale_view(scalex=False, scaley=True)
    ax.set_autoscaley_on(False)
    ax.grid(True, which="major", color="gray", alpha=0.2, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=14)
    return times, values, lines


def validate_ghost_run(run, ghost_run):
    """The overlay shares the road, Human and time grid of the Mixed run."""
    if run.time.shape != ghost_run.time.shape or not np.allclose(
        run.time, ghost_run.time, rtol=0, atol=1e-9,
    ):
        raise ValueError("Mixed e Multi-all devono avere la stessa griglia temporale.")
    for key in ("X_H_initial", "Y_H_initial", "v_H"):
        if not np.allclose(run.sim[key], ghost_run.sim[key]):
            raise ValueError(f"Mixed e Multi-all: scenario Human diverso ({key}).")


def video_frames(
    run, frame_ids, contours, *, with_values=False, include_union=False,
    ghost_run=None, ghost_contours=None,
):
    """Draw the saved trajectory with the layout of the thesis snapshot."""
    with plt.rc_context():
        set_style()
        width, height = VALUE_VIDEO_SIZE if with_values else VIDEO_SIZE
        ahead = VALUE_VIEW_AHEAD if with_values else VIEW_AHEAD
        fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, layout="none")
        road_scale = VIDEO_SIZE[0] / width
        road_width = 0.829 * road_scale * (VIEW_BEHIND + ahead) / (VIEW_BEHIND + VIEW_AHEAD)
        ax = fig.add_axes((0.126 * road_scale, 0.165, road_width, 0.47))
        ax.set(
            xlim=(-VIEW_BEHIND, ahead), ylim=(-2.15, 6.15), aspect="equal",
            xlabel=r"$X\ [\mathrm{m}]$", ylabel=r"$Y\ [\mathrm{m}]$",
            yticks=[-2, 0, 2, 4, 6],
        )
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.spines["bottom"].set_position(("data", ROAD_BOTTOM))
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.xaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        ax.ticklabel_format(axis="x", style="plain", useOffset=False)
        ax.tick_params(axis="x", length=3, pad=4, labelsize=22)
        ax.tick_params(axis="y", length=0, labelsize=22)
        ax.xaxis.label.set_fontsize(24)
        ax.yaxis.label.set_fontsize(24)
        ax.grid(False)

        for y in (ROAD_BOTTOM, ROAD_TOP):
            ax.axhline(y, color="black", linewidth=1.5, zorder=0.6)
        for y in (0, 4):
            ax.axhline(y, color="0.5", linestyle=":", linewidth=1.1, zorder=0.6)
        ax.axhline(2, color="black", linestyle="--", linewidth=1.0, zorder=0.6)

        ego_history, = ax.plot([], [], "-", color="tab:blue", zorder=2.5)
        human_history, = ax.plot([], [], "-", color="tab:orange", zorder=0.2)
        ego_prediction, = ax.plot(
            [], [], "--", color="black", zorder=3, label="MPC prediction",
        )
        human_prediction, = ax.plot(
            [], [], "--", color="tab:orange", zorder=0.3, label="Human prediction",
        )

        _rectangle(ax, np.zeros(3), 4.28, 1.80, "tab:orange", zorder=0.4)
        human_vehicle = ax.patches[-1]
        _rectangle(ax, np.zeros(3), 4.68, 2.20, "tab:blue")
        ego_vehicle = ax.patches[-1]

        road_clip = Rectangle(
            (0, ROAD_BOTTOM), 1, ROAD_TOP - ROAD_BOTTOM,
            transform=ax.get_yaxis_transform(),
        )
        brt_width = 1.2 * plt.rcParams["lines.linewidth"]
        brt_lines = {}
        for metric in run.metrics:
            line = LineCollection(
                [], colors=PALETTE[metric], linestyles="--", linewidths=brt_width,
                zorder=3.5,
            )
            ax.add_collection(line, autolim=False)
            line.set_clip_path(road_clip)
            brt_lines[metric] = line

        handles = [ego_prediction, human_prediction] + [
            Line2D([], [], color=PALETTE[metric], linestyle="--",
                   linewidth=brt_width, label=LABELS[metric])
            for metric in run.metrics
        ]
        if include_union:
            union_width = 1.65 * brt_width
            union_line = LineCollection(
                [], colors=UNION_COLOR, linestyles="-", linewidths=union_width,
                zorder=3.4,
            )
            ax.add_collection(union_line, autolim=False)
            union_line.set_clip_path(road_clip)
            brt_lines["Union"] = union_line
            handles.append(Line2D(
                [], [], color=UNION_COLOR, linestyle="-",
                linewidth=union_width, label="Union",
            ))

        if ghost_run is not None:
            validate_ghost_run(run, ghost_run)
            ghost_states = ghost_run.sim["simX"]
            ghost_predictions = ghost_run.sim["simX_pred"]
            ghost_history, = ax.plot(
                [], [], "-", color="tab:blue", alpha=GHOST_ALPHA, zorder=1.8,
            )
            ghost_prediction, = ax.plot(
                [], [], "--", color="black", alpha=GHOST_ALPHA, zorder=1.9,
            )
            ghost_union_width = 1.65 * brt_width
            ghost_union = LineCollection(
                [], colors=UNION_COLOR, linestyles="-", linewidths=ghost_union_width,
                alpha=GHOST_ALPHA, zorder=2.1,
            )
            ax.add_collection(ghost_union, autolim=False)
            ghost_union.set_clip_path(road_clip)
            _rectangle(ax, np.zeros(3), 4.68, 2.20, "tab:blue", zorder=2.3)
            ghost_vehicle = ax.patches[-1]
            ghost_vehicle.set_alpha(GHOST_ALPHA)
            handles.extend((
                Line2D([], [], color=UNION_COLOR, linestyle="-",
                       linewidth=ghost_union_width, alpha=GHOST_ALPHA, label="Union"),
                Rectangle((0, 0), 1, 1, facecolor="tab:blue", edgecolor="black",
                          alpha=GHOST_ALPHA, label="Multi-all"),
            ))

        fig.legend(
            handles=handles, loc="upper center", bbox_to_anchor=(0.5 * road_scale, 0.985),
            ncol=min(5 if ghost_run is not None else 4, len(handles)), fontsize=22,
            columnspacing=0.4 if ghost_run is not None else 0.8,
            handlelength=1.2 if ghost_run is not None else 1.5,
            handletextpad=0.4, labelspacing=0.35,
            frameon=False,
        )

        states = run.sim["simX"]
        predictions = run.sim["simX_pred"]
        human_initial_x = float(run.sim["X_H_initial"])
        human_y = float(run.sim["Y_H_initial"])
        human_speed = float(run.sim["v_H"])
        stage_dt = run.diagnostic.stage_dt

        try:
            if with_values:
                value_times, values, value_lines = value_panel(fig, ax, run)
            for index in frame_ids:
                ego_x, ego_y, ego_heading = states[index, :3]
                time = index * run.dt
                human_x = human_initial_x + human_speed * time
                ax.set_xlim(ego_x - VIEW_BEHIND, ego_x + ahead)
                ego_transform = Affine2D().rotate(ego_heading).translate(ego_x, ego_y)
                ego_vehicle.set_transform(ego_transform + ax.transData)
                human_vehicle.set_transform(Affine2D().translate(human_x, human_y) + ax.transData)

                ego_history.set_data(states[:index + 1, 0], states[:index + 1, 1])
                human_history.set_data((human_initial_x, human_x), (human_y, human_y))
                if index < len(predictions):
                    prediction = predictions[index]
                    horizon = (len(prediction) - 1) * stage_dt
                    ego_prediction.set_data(prediction[:, 0], prediction[:, 1])
                    human_prediction.set_data(
                        (human_x, human_x + human_speed * horizon), (human_y, human_y),
                    )
                else:
                    ego_prediction.set_data([], [])
                    human_prediction.set_data([], [])

                for metric, line in brt_lines.items():
                    line.set_segments(contours.get((index, metric), ()))
                    line.set_transform(ego_transform + ax.transData)

                if ghost_run is not None:
                    gx, gy, gh = ghost_states[index, :3]
                    ghost_transform = Affine2D().rotate(gh).translate(gx, gy)
                    ghost_vehicle.set_transform(ghost_transform + ax.transData)
                    ghost_history.set_data(
                        ghost_states[:index + 1, 0], ghost_states[:index + 1, 1],
                    )
                    if index < len(ghost_predictions):
                        prediction = ghost_predictions[index]
                        ghost_prediction.set_data(prediction[:, 0], prediction[:, 1])
                    else:
                        ghost_prediction.set_data([], [])
                    ghost_union.set_segments(ghost_contours.get((index, "Union"), ()))
                    ghost_union.set_transform(ghost_transform + ax.transData)

                if with_values:
                    end = np.searchsorted(value_times, time + 1e-10, side="right")
                    for column, line in enumerate(value_lines):
                        line.set_data(value_times[:end], values[:end, column])

                fig.canvas.draw()
                yield fig.canvas.buffer_rgba()
        finally:
            plt.close(fig)


def write_mp4(path, frames, fps, ffmpeg, frame_size=VIDEO_SIZE):
    width, height = frame_size
    with TemporaryDirectory(prefix=".animation_", dir=path.parent) as temp:
        target = Path(temp) / path.name
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgba",
            "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "18",
            "-c:a", "aac", "-b:a", "96k", "-shortest", "-movflags", "+faststart",
            str(target),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                with encoder.stdin as stream:
                    for frame in frames:
                        stream.write(frame)
            except BrokenPipeError as error:
                raise RuntimeError("FFmpeg ha interrotto la codifica.") from error
            if encoder.wait() != 0:
                raise RuntimeError("FFmpeg non ha completato la codifica.")
        target.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run", nargs="?", choices=RUNS, default=DEFAULT_RUN,
        help="Nome del run, Union oppure mixed_vs_union (predefinito: %(default)s).",
    )
    parser.add_argument("--brt-dir", type=Path, default=ROOT / "brt")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--speed", type=float, default=DEFAULT_SPEED,
                        help="Velocità di riproduzione, ad esempio 2 per 2×.")
    parser.add_argument(
        "--value-panel", action=argparse.BooleanOptionalAction,
        default=DEFAULT_VALUE_PANEL, help="Mostra il pannello della value function.",
    )
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps deve essere positivo.")
    if not np.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed deve essere finito e positivo.")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg non trovato nel PATH.")

    include_union = args.run == "Union"
    compare_union = args.run == "mixed_vs_union"
    run_name = "multi_all" if include_union else "mixed" if compare_union else args.run
    run = load_run(run_name, ROOT)
    ghost_run = load_run("multi_all", ROOT) if compare_union else None
    if ghost_run is not None:
        validate_ghost_run(run, ghost_run)
    required_metrics = dict.fromkeys((*run.metrics, *(ghost_run.metrics if ghost_run else ())))
    missing = [metric for metric in required_metrics if not (args.brt_dir / f"{metric}.npz").is_file()]
    if missing:
        parser.error(f"BRT mancanti in {args.brt_dir}: {', '.join(missing)}. Usa --brt-dir.")
    count = max(2, round(run.time[-1] * args.fps / args.speed))
    frame_ids = np.rint(np.linspace(0, len(run.time) - 1, count)).astype(int)
    print(f"{run.name}: preparo i contorni per {count} fotogrammi.", flush=True)
    contours = contour_paths(run, frame_ids, args.brt_dir, include_union=include_union)
    ghost_contours = None
    if ghost_run is not None:
        print("Multi-all: preparo il contorno Union.", flush=True)
        ghost_contours = contour_paths(
            ghost_run, frame_ids, args.brt_dir, include_union=True, include_individual=False,
        )
    suffix = "" if args.speed == 1 else f"_{args.speed:g}x"
    variant = "_values" if args.value_panel else ""
    stem = "animation_Union" if include_union else "animation_mixed_vs_union" if compare_union else "animation_thesis"
    output = run.folder / f"{stem}{variant}{suffix}.mp4"
    print(f"Esporto {output}", flush=True)
    frames = video_frames(
        run, frame_ids, contours, with_values=args.value_panel, include_union=include_union,
        ghost_run=ghost_run, ghost_contours=ghost_contours,
    )
    try:
        frame_size = VALUE_VIDEO_SIZE if args.value_panel else VIDEO_SIZE
        write_mp4(output, frames, args.fps, ffmpeg, frame_size)
    finally:
        frames.close()


if __name__ == "__main__":
    main()

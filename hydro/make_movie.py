"""
This script is used to produce movies of the outputted gridfunctions. It uses ffmpeg,
which needs to be installed in order to use these functions. You have to specify
the path to ffmpeg (im using homebrew on macOS). 
"""

import subprocess
from pathlib import Path


def make_movie(input_dir, fps, output_file):
    """Create an mp4 movie from PNG files in input_dir using ffmpeg."""
    input_path = Path(input_dir)
    output_path = Path(output_file)

    if not input_path.exists():
        raise ValueError(f"Directory does not exist: {input_dir}")

    png_files = sorted(input_path.glob("*.png"))
    if not png_files:
        raise ValueError(f"No PNG files found in {input_dir}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Making movie from {len(png_files)} frames in {input_path}")

    filelist_path = input_path / "frames.txt"
    with open(filelist_path, "w") as f:
        for png in png_files:
            f.write(f"file '{png.resolve()}'\n")

    cmd = [
        "/opt/homebrew/bin/ffmpeg",            #Path to ffmpeg (im using homebrew)
        "-loglevel", "error",
        "-y",
        "-r", str(fps),
        "-f", "concat",
        "-safe", "0",
        "-i", str(filelist_path),
        "-vcodec", "libx264",
        "-pix_fmt", "yuv420p",
        str(output_path),
    ]

    try:
        subprocess.run(cmd, check=True)
    finally:
        if filelist_path.exists():
            filelist_path.unlink()

    print(f"Saved movie to {output_path}")


def make_movies_for_simulation(output_dir, fps=30):
    """Make movies for all standard variable folders."""
    output_dir = Path(output_dir)
    movies_dir = output_dir / "movies"
    movies_dir.mkdir(parents=True, exist_ok=True)

    variables = ["density", "pressure", "u", "v", "vorticity"]

    for var in variables:
        frame_dir = frame_dir = output_dir / "2D_gridfunctions" / var
        movie_file = movies_dir / f"{var}.mp4"

        if frame_dir.exists():
            make_movie(frame_dir, fps, movie_file)
        else:
            print(f"Skipping {var}: directory does not exist")
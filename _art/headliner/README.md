The film on the about page: `film.py` draws it, `mind_shapes.py` holds the shapes the particles take. Jekyll skips
this folder.

    uv run --python 3.13 --with manim --with typst python _art/headliner/film.py

writes `assets/video/headliner-<language>-<theme>.mp4` and a `.webp` poster next to each: English, Russian and Spanish,
light and dark. The words are at the top of `film.py`. The fMRI-like patches and the free energy terrain are drawn, they
are not data. The words are set in Inter if it is installed, in Helvetica Neue otherwise.

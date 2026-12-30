A film on grid cells: a rat runs in a box, and one nerve cell of its brain draws a grid of triangles, after Hafting and
colleagues (2005). Jekyll skips this folder.

    uv run --python 3.13 --with numpy python _art/grid-cells/rat.py        # the numbers
    uv run --python 3.13 --with numpy --with pycairo --with pillow --with typst python _art/grid-cells/film.py

`rat.py` is the model of the run and of the cells. `film.py` draws `assets/video/grid-cells-<language>-<light|dark>.mp4` and
their posters, a minute or two of work; the captions are in `WORDS`. The film is on `_pages/**/glossary/grid-cells.md`,
through `_includes/glossary/film.liquid`.

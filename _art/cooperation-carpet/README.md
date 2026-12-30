The carpet in the post on game theory (`/blog/2026/game-theory-ethics/`): a spatial prisoner's dilemma after Nowak and
May (1992). Jekyll skips this folder.

    uv run --python 3.13 --with numpy --with scipy python _art/cooperation-carpet/game.py    # the numbers in the text
    uv run --python 3.13 --with manim --with scipy python _art/cooperation-carpet/film.py    # the films, about a minute

`game.py` is the game, `film.py` draws `assets/posts/game-theory-ethics/carpet-<light|dark>.mp4` and their posters. The
films have numbers and no words, so the three languages share them.

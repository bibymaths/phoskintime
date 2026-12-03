#!/bin/sh
# Linux activation of the pixi environments (pixi.toml [target.linux-64.activation]).
# libcellml's PyPI wheel (0.7.2, used by sbml2cellml) links against libxml2.so.2 and finds libraries only in its own
# folder (RUNPATH $ORIGIN), while conda-forge's libxml2 (2.14 and later) ships libxml2.so.16 and no longer provides that
# name. A link in libcellml's package folder inside the environment (never the system) to the environment's
# libxml2.so.16 lets it load; its parser and validator work against it (KNOWN_ISSUES V32).
if [ -n "$CONDA_PREFIX" ] && [ -e "$CONDA_PREFIX/lib/libxml2.so.16" ]; then
  for d in "$CONDA_PREFIX"/lib/python3*/site-packages/libcellml; do
    if [ -d "$d" ] && [ ! -e "$d/libxml2.so.2" ]; then
      ln -s "$CONDA_PREFIX/lib/libxml2.so.16" "$d/libxml2.so.2" 2>/dev/null || true
    fi
  done
fi

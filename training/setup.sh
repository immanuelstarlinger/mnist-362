#!/bin/sh
# Linux x86-64 with AVX-512, g++, Python with numpy and sympy. Run inside this folder.
# Needs ./mnist_arrays.npz with x_train, y_train, x_test, y_test (the Keras mnist.npz works)
# and ./jelly_cache/jelly/ with the pinned interpreter (only for b3.py and mk3.py).
set -e
mkdir -p lib out
g++ -O3 -march=native -ffast-math -shared -fPIC -fopenmp aug.cpp -o lib/aug.so
g++ -O3 -march=native -ffast-math -shared -fPIC -fopenmp feat2.cpp -o lib/feat2.so
g++ -O3 -march=native -ffast-math -shared -fPIC tr.cpp -o lib/tr.so
g++ -O3 -march=native -ffast-math -shared -fPIC ref.cpp -o lib/ref.so
g++ -O3 -march=native -ffast-math -shared -fPIC -fopenmp feat3.cpp -o lib/feat3.so

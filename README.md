# Beat the slime mould — entry

`entry.py` designs a railway from population cells and peaks only.

Recipe: candidate nodes are the peaks plus the densest population cells; candidate edges are Delaunay, k-nearest-neighbour and long peak-to-peak links. Starting from an approximate Steiner tree joining all peaks, it greedily adds the edge with the highest benefit per km, where benefit values exact gains in people within 1 km, peak-to-peak directness, and bridge (cut-off) reduction, scaled by city population. Redundant edges are then pruned.

Practice score: 65.3 (real railway beaten in 5 of 5 cities).

Run: `python entry.py city.json network.json`

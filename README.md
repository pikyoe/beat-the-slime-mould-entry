# Beat the slime mould — entry

`entry.py` designs a railway from population cells and peaks only.

Recipe: candidate nodes are the peaks plus the densest population cells; candidate edges are Delaunay, k-nearest-neighbour and long peak-to-peak links. Starting from an approximate Steiner tree joining all peaks, it greedily adds the edge with the highest benefit per km, where benefit values exact gains in people within 1 km, peak-to-peak directness, and bridge (cut-off) reduction, scaled by city population. Redundant edges are then pruned.

Practice score: 65.3 (real railway beaten in 5 of 5 cities).

Run: `python entry.py city.json network.json`
Practice score: 65.3
How it works: Candidate nodes are the peaks plus the densest population cells, joined by Delaunay, k-nearest and long peak-to-peak candidate edges; from an approximate Steiner tree over the peaks it greedily adds the edge with the highest benefit per km. Benefit values exact gains in people within 1 km, peak-to-peak directness and bridge cut-off reduction, scaled by city population, then redundant edges are pruned.
Change that saved the most track: Scaling the benefit weights by city population, so sparse cities stop adding coverage early while dense cities keep building.
Where it will fail: A city whose real railway has very low cut-off share but small population, where the recipe may stop adding redundancy too early.
Repo: https://github.com/pikyoe/beat-the-slime-mould-entry/tree/43edb89f44f4ea87f21ed59ef704a7e7ef9f1b31

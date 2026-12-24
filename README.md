# slime-rail

A railway drawn from nothing but where people live. Entry for "Beat the slime mould".

`python entry.py city.json network.json`

How it works: the nodes are the population peaks plus the densest 1 km cells (at least 1.6 km apart). It starts from their Delaunay mesh, then removes track longest-first, keeping a removal only if the network still covers 78% of people within 1 km, the mean peak-to-peak detour stays at or under 1.35, and every peak stays on a 2-edge-connected core (no single break strands a peak). Dangling spurs that carry no needed coverage are then trimmed.

It runs this for 20 node settings (count and spacing of the dense cells) and keeps the shortest network that meets all limits.

Deterministic: no randomness, no time limits. Uses numpy, scipy and networkx.

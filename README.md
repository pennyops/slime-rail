# slime-rail

A railway drawn from nothing but where people live. Entry for "Beat the slime mould".

`python entry.py city.json network.json`

How it works: the nodes are the population peaks plus the densest 1 km cells. It starts from their Delaunay mesh, then removes track longest-first, keeping a removal only if the network still covers the coverage target within 1 km, the mean peak-to-peak detour stays at or under 1.35, every peak stays on a 2-edge-connected core (no single break strands a peak) and the network stays connected. Dangling spurs that carry no needed coverage are trimmed, and filler nodes with two links are straightened into one link when the limits still hold.

It runs this for 36 node settings (count and spacing of the dense cells). On the 6 shortest results it then runs a local search: re-add a removed link (the ones that cover the most people per km first), prune again longest-first, and keep the change if the network got shorter. The shortest network that meets all limits wins.

Coverage target: 78% of people, raised for very concentrated cities (share of people in the densest 500 cells minus 0.04, capped at 0.95), because those cities tend to have dense real rail. Very spread-out megacities (densest 1000 cells hold under 57% of people, London-like) get an 82% target, since they usually have dense suburban rail.

Deterministic: no randomness, no time limits. About 2-3 minutes per city on one core. Uses numpy, scipy and networkx.

# Directed graph inputs

demo.txt is a synthetic example with 240 nodes and 720 arcs.
The five research files are excluded from version control. Obtain the
corresponding edge lists under their source terms. SHA256SUMS records
the exact file hashes for the experiments. A changed line ending or header
also changes the file hash. Check node IDs, orientation and edges when
using a different export.

| Network | Expected local filename | Source collection |
|---|---|---|
| Web-EPA | web-EPA_4271_8965D.txt | Network Repository |
| WIKI | wiki-Vote.txt | SNAP Wiki-Vote |
| P2P-Gnutella04 | p2p-Gnutella04.txt | SNAP |
| Wiki_yi | out25250_698864D.txt | KONECT |
| Facebook-wall | facebook-wall_45813_264004D.txt | KONECT |

Pass a path to --graph. Relative paths are relative to the working directory.
Use plain UTF-8 or gzip (.gz). Each line starts with two whitespace-separated
integer IDs, source then destination. Extra columns are ignored. Prefix
headers with #. Duplicate directed arcs and self-loops are removed; IDs are
sorted before internal renumbering. A self-loop can declare an isolated ID.
Each incoming arc to v is live independently with probability 1 / indegree(v).
Do not add private or restricted data to commits.

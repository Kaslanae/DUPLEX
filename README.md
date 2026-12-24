# DUPLEX

**Utility-Guided Knowledge Sharing for Efficient and Privacy-Preserving Edge–Cloud Collaboration**

DUPLEX dynamically selects proxy subspaces under an upload budget. Each edge
client sends the final submodel and the indices of public inputs on which
the proxy and its local teacher agree. The cloud reconstructs the proxy
and generates teacher answers for the retained inputs.

![DUPLEX edge and cloud architecture](architecture/architecture.png)

## Code

| Module | Contents |
| --- | --- |
| [duplex](duplex/) | Budget constraints, second-order scoring, top-K selection, agreement filtering and proxy reconstruction |
| [privacy](privacy/) | Per-client RDP composition for the SLM and proxy using Opacus |
| [validation](validation/) | Noise response, gradient discrepancy, prediction accuracy and plotting (Fig. 3), plus the quadratic moment identity (Appendix A) |
| [jetson](jetson/) | Jetson Orin NX telemetry, runtime, throughput, unified memory, power and energy summaries |

## Getting started

For the full package, use Python 3.10+ in a fresh environment and run
`python -m pip install -r requirements.txt`. For Jetson monitoring alone,
skip this installation and use the system `tegrastats` utility.

```python
from privacy import paper_budgets

print(paper_budgets())  # Per-run ε at δ = 1e-5: strict ≈ 2.80, wide ≈ 4.84
```


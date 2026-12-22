# Run the tests

From the repository root, run `python -m unittest`. The offline catalog tests need only Python 3.10+. Install the [full requirements](../requirements.txt) to enable all ten tests.

The suite checks the 517 catalog IDs, weighted costs, gradients, label conversions and paired comparisons. The comparison tests use synthetic inputs and a mock judge. They require no portraits, GPU or running inference server.

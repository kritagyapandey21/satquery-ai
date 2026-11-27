import os
import tempfile


TEST_DATA_DIR = tempfile.mkdtemp(prefix="satquery-tests-")
os.environ["SATQUERY_DATA_DIR"] = TEST_DATA_DIR
# Tests never hit the network unless a test enables it explicitly.
os.environ["SATQUERY_LIVE_IMAGERY"] = "0"
